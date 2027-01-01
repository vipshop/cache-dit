"""Lifecycle bounds for cache_dit.serve: shutdown grace, bounded history, optional limits."""

from __future__ import annotations

import asyncio
import logging
import sys
import threading
import time
from contextlib import contextmanager
from unittest.mock import AsyncMock

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from cache_dit.cli.serve import app as app_module
from cache_dit.cli.serve import cli as serve_cli
from cache_dit.cli.serve import video as video_module
from cache_dit.cli.serve.app import create_app
from cache_dit.cli.serve.engine import ServeEngine
from cache_dit.cli.serve.protocol import ServeError
from cache_dit.cli.serve.store import OutputStore
from conftest import make_args


@contextmanager
def _capture_records(logger_obj, level=logging.WARNING):
  records = []

  class _Collector(logging.Handler):

    def emit(self, record):
      records.append(record)

  handler = _Collector(level=level)
  old_level = logger_obj.level
  logger_obj.addHandler(handler)
  logger_obj.setLevel(level)
  try:
    yield records
  finally:
    logger_obj.removeHandler(handler)
    logger_obj.setLevel(old_level)


def _wait_for_terminal(client: TestClient, video_id: str, timeout: float = 10.0) -> dict:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    response = client.get(f"/v1/videos/{video_id}")
    assert response.status_code == 200, response.text
    payload = response.json()
    if payload["status"] in ("completed", "failed"):
      return payload
    time.sleep(0.01)
  pytest.fail(f"video {video_id} did not reach a terminal state")


@pytest.mark.parametrize(("output_format", "suffix"), [("png", ".png"), ("jpeg", ".jpg"),
                                                       ("webp", ".webp")])
def test_output_store_uses_one_uuid_for_record_id_and_file_name(tmp_path, output_format, suffix):
  store = OutputStore(str(tmp_path))
  image = Image.new("RGB", (8, 8), (1, 2, 3))
  record, _payload, _size = store.save(
    image,
    output_format=output_format,
    seed=0,
    size="8x8",
    include_b64=False,
  )
  token = record.id.removeprefix("img_")
  assert len(token) == 32 and int(token, 16) >= 0
  assert record.path.name == f"{record.id}{suffix}"
  assert record.path.stem == record.id
  assert record.path.exists()
  assert store.max_records == 256
  assert store.get(record.id) is record


def test_output_store_bounds_retained_records(tmp_path):
  store = OutputStore(str(tmp_path), max_records=2)
  image = Image.new("RGB", (8, 8), (1, 2, 3))
  records = [
    store.save(image, output_format="png", seed=index, size="8x8", include_b64=False)[0]
    for index in range(3)
  ]
  assert list(store._records) == [records[1].id, records[2].id]
  assert not records[0].path.exists()
  assert records[1].path.exists() and records[2].path.exists()
  with pytest.raises(ServeError) as excinfo:
    store.get(records[0].id)
  assert excinfo.value.status_code == 404


def test_output_store_eviction_keeps_pinned_download_readable(tmp_path):
  store = OutputStore(str(tmp_path), max_records=1)
  image = Image.new("RGB", (8, 8), (1, 2, 3))
  first = store.save(image, output_format="png", seed=0, size="8x8", include_b64=False)[0]
  pinned = store.acquire_content(first.id)
  second = store.save(image, output_format="png", seed=1, size="8x8", include_b64=False)[0]
  assert list(store._records) == [second.id]
  with pytest.raises(ServeError) as excinfo:
    store.get(first.id)
  assert excinfo.value.status_code == 404
  assert first.path.exists()
  store.release_content(pinned)
  assert not first.path.exists()


def test_output_store_keeps_a_file_pinned_during_concurrent_eviction(tmp_path, monkeypatch):
  store = OutputStore(str(tmp_path), max_records=1)
  image = Image.new("RGB", (8, 8), (1, 2, 3))
  first = store.save(image, output_format="png", seed=0, size="8x8", include_b64=False)[0]
  original_get = store.get
  acquired = threading.Event()
  proceed = threading.Event()
  evicted = threading.Event()

  def slow_get(image_id):
    record = original_get(image_id)
    acquired.set()
    assert proceed.wait(2)
    return record

  monkeypatch.setattr(store, "get", slow_get)
  holder = {}

  def acquire():
    holder["record"] = store.acquire_content(first.id)

  def evict():
    store.save(image, output_format="png", seed=1, size="8x8", include_b64=False)
    evicted.set()

  acquire_thread = threading.Thread(target=acquire)
  acquire_thread.start()
  assert acquired.wait(2)
  evict_thread = threading.Thread(target=evict)
  evict_thread.start()
  # While the lookup is inside the locked acquire, eviction must not run.
  assert not evicted.wait(0.5)
  proceed.set()
  acquire_thread.join(timeout=5)
  evict_thread.join(timeout=5)

  pinned = holder["record"]
  assert pinned is first
  assert pinned.active_downloads == 1
  assert pinned.deleting is True
  assert pinned.path.exists()
  store.release_content(pinned)
  assert pinned.active_downloads == 0
  assert not pinned.path.exists()


def test_output_store_concurrent_acquire_release_preserves_pin_count(tmp_path):
  store = OutputStore(str(tmp_path), max_records=None)
  image = Image.new("RGB", (8, 8), (1, 2, 3))
  record = store.save(image, output_format="png", seed=0, size="8x8", include_b64=False)[0]
  barrier = threading.Barrier(6)
  errors = []

  def worker():
    try:
      barrier.wait()
      for _ in range(100):
        store.acquire_content(record.id)
        store.release_content(record)
    except Exception as exc:
      errors.append(exc)

  threads = [threading.Thread(target=worker) for _ in range(6)]
  for thread in threads:
    thread.start()
  for thread in threads:
    thread.join(timeout=10)
  assert errors == []
  assert record.active_downloads == 0
  assert record.path.exists()


def test_evicted_image_content_returns_404(model, tmp_path):
  app = create_app(model, make_args(tmp_path, max_history=1))
  client = TestClient(app)
  first = client.post(
    "/v1/images/generations",
    json={
      "prompt": "first",
      "size": "32x32",
      "response_format": "url"
    },
  )
  second = client.post(
    "/v1/images/generations",
    json={
      "prompt": "second",
      "size": "32x32",
      "response_format": "url"
    },
  )
  assert first.status_code == 200 and second.status_code == 200
  assert client.get(first.json()["data"][0]["url"]).status_code == 404
  assert client.get(second.json()["data"][0]["url"]).status_code == 200


def test_video_jobs_bound_terminal_history(video_model, tmp_path):
  app = create_app(video_model, make_args(tmp_path, max_history=2))
  with TestClient(app) as client:
    done = []
    for index in range(3):
      response = client.post("/v1/videos", json={"prompt": str(index), "num_frames": 5, "fps": 1})
      assert response.status_code == 200, response.text
      video_id = response.json()["id"]
      assert _wait_for_terminal(client, video_id)["status"] == "completed"
      done.append(video_id)
    assert list(app.state.videos._jobs) == done[1:]
    assert client.get(f"/v1/videos/{done[0]}").status_code == 404
    assert not (tmp_path / "videos" / f"{done[0]}.mp4").exists()
    assert (tmp_path / "videos" / f"{done[1]}.mp4").exists()
    assert (tmp_path / "videos" / f"{done[2]}.mp4").exists()
    listed = client.get("/v1/videos?limit=10").json()
    assert [item["id"] for item in listed["data"]] == list(reversed(done[1:]))


def test_video_manager_defaults_keep_optional_limits_disabled(model, video_model, tmp_path):
  app = create_app(video_model, make_args(tmp_path))
  assert app.state.videos.max_queue_depth is None
  assert app.state.videos.max_history == 256
  assert app.state.videos.shutdown_grace_timeout_s == 5.0
  assert app.state.engine.request_timeout_s is None
  assert app.state.engine.store.max_records == 256
  default_engine = ServeEngine(model, served_model_name="fake", output_dir=str(tmp_path))
  assert default_engine.request_timeout_s is None


def test_video_queue_depth_rejects_excess_jobs(video_model, tmp_path):
  started = threading.Event()
  release = threading.Event()
  original_infer = video_model.infer

  def blocking_infer(kwargs, *, seed=None):
    started.set()
    assert release.wait(5)
    return original_infer(kwargs, seed=seed)

  video_model.infer = blocking_infer
  app = create_app(video_model, make_args(tmp_path, max_queue_depth=1))
  try:
    with TestClient(app) as client:
      first = client.post("/v1/videos", json={"prompt": "running", "num_frames": 5})
      assert first.status_code == 200, first.text
      first_id = first.json()["id"]
      assert started.wait(2)
      rejected = client.post("/v1/videos", json={"prompt": "overflow", "num_frames": 5})
      assert rejected.status_code == 429
      assert rejected.json()["error"]["code"] == "queue_full"
      assert list(app.state.videos._jobs) == [first_id]
      release.set()
      assert _wait_for_terminal(client, first_id)["status"] == "completed"
      third = client.post("/v1/videos", json={"prompt": "after release", "num_frames": 5})
      assert third.status_code == 200, third.text
      assert _wait_for_terminal(client, third.json()["id"])["status"] == "completed"
  finally:
    release.set()


def test_request_timeout_bounds_wait_for_inference_slot(model, tmp_path):
  engine = ServeEngine(
    model,
    served_model_name="fake",
    output_dir=str(tmp_path),
    request_timeout_s=0.05,
  )
  data = {
    "prompt": "x",
    "size": "32x32",
    "seed": 0,
    "response_format": "b64_json",
    "output_format": "jpeg",
  }

  async def run_test():
    await engine._lock.acquire()
    try:
      started = time.monotonic()
      with pytest.raises(ServeError) as excinfo:
        await engine.run(data, base_url="http://testserver/")
      elapsed = time.monotonic() - started
    finally:
      engine._lock.release()
    assert excinfo.value.status_code == 504
    assert excinfo.value.code == "request_timeout"
    assert elapsed < 1.0
    response = await engine.run(data, base_url="http://testserver/")
    assert response.output_bytes > 0

  asyncio.run(run_test())


def test_default_request_timeout_waits_for_the_slot(model, tmp_path):
  engine = ServeEngine(model, served_model_name="fake", output_dir=str(tmp_path))
  data = {
    "prompt": "x",
    "size": "32x32",
    "seed": 0,
    "response_format": "b64_json",
    "output_format": "jpeg",
  }

  async def run_test():
    await engine._lock.acquire()

    async def release_slot():
      await asyncio.sleep(0.05)
      engine._lock.release()

    releaser = asyncio.create_task(release_slot())
    response = await engine.run(data, base_url="http://testserver/")
    await releaser
    return response

  response = asyncio.run(run_test())
  assert response.output_bytes > 0


def test_shutdown_grace_timeout_bounds_stuck_video_close(video_model, tmp_path):
  started = threading.Event()
  release = threading.Event()
  original_infer = video_model.infer

  def blocking_infer(kwargs, *, seed=None):
    started.set()
    release.wait(5)
    return original_infer(kwargs, seed=seed)

  video_model.infer = blocking_infer
  engine = ServeEngine(video_model, served_model_name="fake", output_dir=str(tmp_path))
  videos = video_module.VideoJobManager(engine, shutdown_grace_timeout_s=0.05)

  async def run_test():
    created = videos.create({"prompt": "stuck", "num_frames": 5, "fps": 1, "size": "32x32"})
    assert await asyncio.to_thread(started.wait, 2)
    job = videos._jobs[created.id]
    started_shutdown = time.monotonic()
    with _capture_records(video_module.logger) as records:
      await videos.close()
    elapsed = time.monotonic() - started_shutdown
    assert elapsed < 1.0, elapsed
    assert job.status == "failed"
    assert job.error["code"] == "cancelled"
    assert job.completed_at is not None
    assert any("Timed out waiting" in record.getMessage() for record in records), records
    release.set()
    await asyncio.wait({job.task}, timeout=2.0)

  try:
    asyncio.run(run_test())
  finally:
    release.set()


def test_close_marks_save_phase_cancellation_terminal(video_model, tmp_path, monkeypatch):
  save_started = threading.Event()
  release_save = threading.Event()

  def blocking_save_video(self, path, *, fps=None, strict_audio=False):
    save_started.set()
    release_save.wait(5)
    return None

  monkeypatch.setattr("cache_dit.cli.registers.ModelOutput.save_video", blocking_save_video)
  engine = ServeEngine(video_model, served_model_name="fake", output_dir=str(tmp_path))
  videos = video_module.VideoJobManager(engine, shutdown_grace_timeout_s=0.05)

  async def run_test():
    created = videos.create({"prompt": "stuck save", "num_frames": 5, "fps": 1, "size": "32x32"})
    assert await asyncio.to_thread(save_started.wait, 2)
    job = videos._jobs[created.id]
    assert job.status == "in_progress"
    with _capture_records(video_module.logger) as records:
      await videos.close()
    assert any("Timed out waiting" in record.getMessage() for record in records), records
    assert job.status == "failed"
    assert job.error["code"] == "cancelled"
    assert job.completed_at is not None
    assert videos._active_count() == 0
    release_save.set()
    await asyncio.wait({job.task}, timeout=2.0)

  try:
    asyncio.run(run_test())
  finally:
    release_save.set()


def test_releasing_file_response_releases_pin_when_send_fails(model, tmp_path):
  from cache_dit.cli.serve.app import _ReleasingFileResponse

  app = create_app(model, make_args(tmp_path, max_history=1))
  store = app.state.engine.store
  image = Image.new("RGB", (8, 8), (1, 2, 3))
  first = store.save(image, output_format="png", seed=0, size="8x8", include_b64=False)[0]
  pinned = store.acquire_content(first.id)
  store.save(image, output_format="png", seed=1, size="8x8", include_b64=False)
  assert pinned.deleting is True and pinned.path.exists()
  response = _ReleasingFileResponse(
    pinned.path,
    media_type=pinned.media_type,
    filename=pinned.path.name,
    release=lambda: store.release_content(pinned),
  )

  async def receive():
    await asyncio.sleep(0)
    return {"type": "http.request", "body": b"", "more_body": False}

  async def failing_send(message):
    if message["type"] == "http.response.body":
      raise RuntimeError("client disconnected")

  scope = {
    "type": "http",
    "method": "GET",
    "headers": [],
    "path": str(pinned.path),
    "asgi": {
      "spec_version": "2.4"
    },
  }

  async def run_test():
    with pytest.raises(RuntimeError, match="client disconnected"):
      await response(scope, receive, failing_send)
    with pytest.raises(RuntimeError):
      await response(scope, receive, failing_send)

  asyncio.run(run_test())
  assert pinned.active_downloads == 0
  assert not pinned.path.exists()


def test_image_content_releases_pin_when_response_construction_fails(model, tmp_path, monkeypatch):
  from cache_dit.cli.serve import app as app_module

  app = create_app(model, make_args(tmp_path))
  client = TestClient(app, raise_server_exceptions=False)
  created = client.post(
    "/v1/images/generations",
    json={
      "prompt": "x",
      "size": "32x32",
      "response_format": "url"
    },
  )
  assert created.status_code == 200, created.text
  url = created.json()["data"][0]["url"]
  image_id = url.rstrip("/").split("/")[-2]
  record = app.state.engine.store.get(image_id)

  def explode(*args, **kwargs):
    raise RuntimeError("response init failed")

  monkeypatch.setattr(app_module, "_ReleasingFileResponse", explode)
  response = client.get(url)
  assert response.status_code == 500
  assert record.active_downloads == 0


def test_lifespan_bounds_stuck_video_job_and_closes_engine(video_model, tmp_path):
  started = threading.Event()
  release = threading.Event()
  original_infer = video_model.infer

  def blocking_infer(kwargs, *, seed=None):
    started.set()
    release.wait(1)
    return original_infer(kwargs, seed=seed)

  video_model.infer = blocking_infer
  app = create_app(video_model, make_args(tmp_path, shutdown_grace_timeout=0.05))
  try:
    with _capture_records(video_module.logger) as records:
      with TestClient(app) as client:
        response = client.post("/v1/videos", json={"prompt": "stuck", "num_frames": 5})
        assert response.status_code == 200, response.text
        assert started.wait(2)
        job = app.state.videos._jobs[response.json()["id"]]
    assert video_model.closed is True
    assert any("Timed out waiting" in record.getMessage() for record in records), records
    assert job.status == "failed"
    assert job.error["code"] == "cancelled"
  finally:
    release.set()


def test_lifespan_still_closes_engine_when_video_close_fails(model, tmp_path):
  app = create_app(model, make_args(tmp_path))
  app.state.videos.close = AsyncMock(side_effect=RuntimeError("video close boom"))
  with _capture_records(app_module.logger) as records:
    with TestClient(app) as client:
      assert client.get("/health").status_code == 200
  assert model.closed is True
  assert any(record.exc_info is not None for record in records), records


def test_serve_cli_exposes_optional_lifecycle_flags(monkeypatch):
  monkeypatch.setattr(
    sys,
    "argv",
    [
      "cache-dit-serve",
      "flux",
      "--max-queue-depth",
      "4",
      "--request-timeout",
      "2.5",
      "--shutdown-grace-timeout",
      "1.5",
      "--max-history",
      "7",
    ],
  )
  args = serve_cli.get_serve_args()
  assert args.max_queue_depth == 4
  assert args.request_timeout == 2.5
  assert args.shutdown_grace_timeout == 1.5
  assert args.max_history == 7

  monkeypatch.setattr(sys, "argv", ["cache-dit-serve", "flux"])
  defaults = serve_cli.get_serve_args()
  assert defaults.max_queue_depth is None
  assert defaults.request_timeout is None
  assert defaults.shutdown_grace_timeout == 5.0
  assert defaults.max_history == 256


@pytest.mark.parametrize(
  "flag",
  [
    ["--max-queue-depth", "0"],
    ["--max-history", "0"],
    ["--request-timeout", "0"],
    ["--shutdown-grace-timeout", "-1"],
  ],
)
def test_serve_cli_rejects_invalid_lifecycle_flags(monkeypatch, flag):
  monkeypatch.setattr(sys, "argv", ["cache-dit-serve", "flux", *flag])
  with pytest.raises(SystemExit):
    serve_cli.get_serve_args()
