"""OpenAI Videos protocol, lifecycle and real media regression tests."""

from __future__ import annotations

import asyncio
import json
import subprocess
import threading
import time
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from openai.types.video import Video

from cache_dit.cli.registers import ExampleOutputData, ExampleType
from cache_dit.cli.serve.app import create_app
from conftest import FakeExample, FakeVideoPipe, make_args, png_bytes


def wait_for_terminal(client: TestClient,
                      video_id: str,
                      *,
                      timeout: float = 10.0,
                      headers: dict | None = None) -> dict:
  deadline = time.monotonic() + timeout
  while time.monotonic() < deadline:
    response = client.get(f"/v1/videos/{video_id}", headers=headers)
    assert response.status_code == 200, response.text
    payload = response.json()
    if payload["status"] in ("completed", "failed"):
      return payload
    time.sleep(0.01)
  pytest.fail(f"video {video_id} did not reach a terminal state")


def ffprobe(path) -> dict:
  result = subprocess.run(
    [
      "ffprobe",
      "-v",
      "error",
      "-count_frames",
      "-show_streams",
      "-show_format",
      "-of",
      "json",
      str(path),
    ],
    check=True,
    capture_output=True,
    text=True,
  )
  return json.loads(result.stdout)


def test_video_json_lifecycle_real_mp4_and_delete(video_example, tmp_path):
  with TestClient(create_app(video_example, make_args(tmp_path))) as client:
    response = client.post(
      "/v1/videos",
      json={
        "model": "fake",
        "prompt": "a moving cat",
        "seconds": "5",
        "fps": 1,
        "size": "32x32",
        "seed": 7,
      },
    )
    assert response.status_code == 200, response.text
    queued = response.json()
    assert queued["object"] == "video"
    assert queued["status"] == "queued"
    assert queued["progress"] == 0
    assert queued["seconds"] == "5"
    assert queued["num_frames"] == 5
    assert queued["size"] == "32x32"
    assert queued["seed"] == 7

    completed = wait_for_terminal(client, queued["id"])
    assert completed["status"] == "completed"
    assert completed["progress"] == 100
    assert completed["completed_at"] is not None
    assert completed["inference_time_s"] >= 0
    assert completed["serialization_time_s"] >= 0
    assert completed["output_bytes"] > 0

    response = client.get(f"/v1/videos/{queued['id']}/content?variant=video")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("video/mp4")
    output = tmp_path / "wan.mp4"
    output.write_bytes(response.content)
    metadata = ffprobe(output)
    stream = next(stream for stream in metadata["streams"] if stream["codec_type"] == "video")
    assert (stream["width"], stream["height"]) == (32, 32)
    assert stream["r_frame_rate"] == "1/1"
    assert stream["nb_read_frames"] == "5"
    assert float(metadata["format"]["duration"]) == pytest.approx(5.0, abs=0.05)

    response = client.get(f"/v1/videos/{queued['id']}/content?variant=thumbnail")
    assert response.status_code == 400
    response = client.delete(f"/v1/videos/{queued['id']}")
    assert response.json() == {
      "id": queued["id"],
      "object": "video.deleted",
      "deleted": True,
    }
    assert client.get(f"/v1/videos/{queued['id']}").status_code == 404
    assert not (tmp_path / "videos" / f"{queued['id']}.mp4").exists()


def test_audio_video_has_native_fps_and_audio_track(audio_video_example, tmp_path):
  with TestClient(create_app(audio_video_example, make_args(tmp_path))) as client:
    response = client.post(
      "/v1/videos",
      json={
        "prompt": "music",
        "num_frames": 124,
        "size": "32x32"
      },
    )
    assert response.status_code == 200, response.text
    video_id = response.json()["id"]
    completed = wait_for_terminal(client, video_id)
    assert completed["fps"] == 24
    assert completed["audio_sampling_rate"] == 32000
    assert float(completed["seconds"]) == pytest.approx(124 / 24)
    content = client.get(f"/v1/videos/{video_id}/content")
    output = tmp_path / "h3.mp4"
    output.write_bytes(content.content)
    metadata = ffprobe(output)
    video = next(stream for stream in metadata["streams"] if stream["codec_type"] == "video")
    audio = next(stream for stream in metadata["streams"] if stream["codec_type"] == "audio")
    assert video["r_frame_rate"] == "24/1"
    assert video["nb_read_frames"] == "124"
    assert int(audio["sample_rate"]) == 32000


def test_multipart_create_and_input_reference_rejection(video_example, tmp_path):
  with TestClient(create_app(video_example, make_args(tmp_path))) as client:
    response = client.post(
      "/v1/videos",
      files={
        "prompt": (None, "multipart"),
        "num_frames": (None, "5"),
        "fps": (None, "1"),
        "size": (None, "32x32"),
      },
    )
    assert response.status_code == 200, response.text
    video_id = response.json()["id"]
    assert wait_for_terminal(client, video_id)["status"] == "completed"
    response = client.post(
      "/v1/videos",
      files={
        "prompt": (None, "image conditioned"),
        "input_reference": ("input.png", png_bytes(), "image/png"),
      },
    )
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "input_reference"
    response = client.post("/v1/videos", json={"prompt": "x", "input_reference": {"id": "x"}})
    assert response.status_code == 400


def test_video_mapping_alignment_duration_and_steps_lock(audio_video_example, tmp_path):
  with TestClient(create_app(audio_video_example, make_args(tmp_path))) as client:
    response = client.post("/v1/videos", json={"prompt": "too short", "seconds": "4"})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "seconds"
    response = client.post("/v1/videos", json={"prompt": "x", "seconds": "5", "num_frames": 124})
    assert response.status_code == 400
    response = client.post("/v1/videos", json={"prompt": "x", "num_frames": 124, "fps": 12})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "fps"
    response = client.post("/v1/videos", json={"prompt": "x", "num_inference_steps": 2})
    assert response.status_code == 200
    wait_for_terminal(client, response.json()["id"])

  locked = FakeExample(ExampleType.T2V, sample_sigmas=[1.0, 0.5])
  with TestClient(create_app(locked, make_args(tmp_path))) as client:
    response = client.post("/v1/videos", json={"prompt": "x", "num_inference_steps": 1})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "steps_locked"
    response = client.post("/v1/videos", json={"prompt": "x", "num_inference_steps": 2})
    assert response.status_code == 200
    wait_for_terminal(client, response.json()["id"])


@pytest.mark.parametrize("field", ["audio", "sampling_rate"])
def test_t2va_missing_required_audio_metadata_fails(audio_video_example, tmp_path, monkeypatch,
                                                    field):
  original_call = FakeVideoPipe.__call__

  def drop_audio_field(self, **kwargs):
    output = original_call(self, **kwargs)
    if self.task is ExampleType.T2VA:
      output[field] = None
    return output

  monkeypatch.setattr(FakeVideoPipe, "__call__", drop_audio_field)
  with TestClient(create_app(audio_video_example, make_args(tmp_path))) as client:
    response = client.post("/v1/videos", json={"prompt": "music", "num_frames": 124})
    video_id = response.json()["id"]
    failed = wait_for_terminal(client, video_id)
    assert failed["status"] == "failed"
    assert client.get(f"/v1/videos/{video_id}/content").status_code == 409
    assert not (tmp_path / "videos" / f"{video_id}.mp4").exists()


def test_strict_audio_mux_failure_never_falls_back_to_video_only(tmp_path):
  output = ExampleOutputData(video=[object()], audio=object(), audio_sampling_rate=32000)
  with (patch("diffusers.utils.export_utils.encode_video",
              side_effect=ImportError("no PyAV")), patch("cache_dit.cli.registers.export_to_video")
        as fallback):
    with pytest.raises(ImportError, match="no PyAV"):
      output.save_video(str(tmp_path / "strict.mp4"), fps=24, strict_audio=True)
  fallback.assert_not_called()


def test_video_rejects_malformed_json_and_non_finite_numbers(video_example, tmp_path):
  with TestClient(create_app(video_example, make_args(tmp_path))) as client:
    response = client.post(
      "/v1/videos",
      content="{",
      headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_json"
    for field, value in (
      ("seconds", float("nan")),
      ("seconds", float("inf")),
      ("fps", float("nan")),
      ("fps", float("inf")),
    ):
      response = client.post(
        "/v1/videos",
        content=json.dumps({
          "prompt": "x",
          field: value
        }),
        headers={"Content-Type": "application/json"},
      )
      assert response.status_code == 400, (field, value, response.text)
      assert response.json()["error"]["param"] == field


def test_delete_waits_for_acquired_download_before_unlink(video_example, tmp_path):
  app = create_app(video_example, make_args(tmp_path))
  with TestClient(app) as client:
    response = client.post("/v1/videos", json={"prompt": "x", "num_frames": 5, "fps": 1})
    video_id = response.json()["id"]
    assert wait_for_terminal(client, video_id)["status"] == "completed"
    job = app.state.videos.acquire_content(video_id, variant="video")
    assert client.delete(f"/v1/videos/{video_id}").status_code == 200
    assert job.path.exists()
    assert client.get(f"/v1/videos/{video_id}/content").status_code == 404
    asyncio.run(app.state.videos.release_content(job))
    assert not job.path.exists()


def test_video_list_pagination_is_stable(video_example, tmp_path):
  with TestClient(create_app(video_example, make_args(tmp_path))) as client:
    ids = []
    for index in range(3):
      response = client.post("/v1/videos", json={"prompt": str(index), "num_frames": 5, "fps": 1})
      ids.append(response.json()["id"])
    for video_id in ids:
      wait_for_terminal(client, video_id)
    first = client.get("/v1/videos?limit=2&order=desc").json()
    assert first["object"] == "list"
    assert [item["id"] for item in first["data"]] == list(reversed(ids))[:2]
    assert first["has_more"] is True
    assert first["first_id"] == ids[-1]
    assert first["last_id"] == ids[-2]
    second = client.get(f"/v1/videos?limit=2&order=desc&after={first['last_id']}").json()
    assert [item["id"] for item in second["data"]] == ids[:1]
    assert second["has_more"] is False
    ascending = client.get("/v1/videos?limit=3&order=asc").json()
    assert [item["id"] for item in ascending["data"]] == ids
    assert client.get("/v1/videos?after=missing").status_code == 400


def test_video_failure_is_visible_and_deletable(video_example, tmp_path):

  def fail(kwargs, *, seed=None):
    raise RuntimeError("deliberate inference failure")

  video_example.infer = fail
  with TestClient(create_app(video_example, make_args(tmp_path))) as client:
    response = client.post("/v1/videos", json={"prompt": "x", "num_frames": 5})
    video_id = response.json()["id"]
    failed = wait_for_terminal(client, video_id)
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "inference_failed"
    assert "deliberate inference failure" in failed["error"]["message"]
    assert client.get(f"/v1/videos/{video_id}/content").status_code == 409
    assert client.delete(f"/v1/videos/{video_id}").status_code == 200


def test_audio_mux_failure_marks_job_failed(audio_video_example, tmp_path):
  with (
      patch("cache_dit.cli.registers.ExampleOutputData.save_video",
            side_effect=ImportError("PyAV is unavailable")),
      TestClient(create_app(audio_video_example, make_args(tmp_path))) as client,
  ):
    response = client.post("/v1/videos", json={"prompt": "x", "num_frames": 124})
    failed = wait_for_terminal(client, response.json()["id"])
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "inference_failed"
    assert "PyAV is unavailable" in failed["error"]["message"]


def test_queued_delete_running_delete_and_shutdown(video_example, tmp_path):
  started = threading.Event()
  release = threading.Event()
  original_infer = video_example.infer

  def blocking_infer(kwargs, *, seed=None):
    started.set()
    assert release.wait(5)
    return original_infer(kwargs, seed=seed)

  video_example.infer = blocking_infer
  app = create_app(video_example, make_args(tmp_path))
  with TestClient(app) as client:
    first = client.post("/v1/videos", json={"prompt": "running", "num_frames": 5}).json()
    second = client.post("/v1/videos", json={"prompt": "queued", "num_frames": 5}).json()
    assert started.wait(2)
    assert client.get(f"/v1/videos/{second['id']}").json()["status"] == "queued"
    assert client.delete(f"/v1/videos/{second['id']}").status_code == 200
    assert client.get(f"/v1/videos/{second['id']}").status_code == 404
    response = client.delete(f"/v1/videos/{first['id']}")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "video_running"
    release.set()
    assert wait_for_terminal(client, first["id"])["status"] == "completed"
  assert video_example.closed


def test_shutdown_cancels_queued_and_waits_for_running(video_example, tmp_path):
  started = threading.Event()
  release = threading.Event()
  original_infer = video_example.infer

  def blocking_infer(kwargs, *, seed=None):
    started.set()
    assert release.wait(5)
    return original_infer(kwargs, seed=seed)

  video_example.infer = blocking_infer
  app = create_app(video_example, make_args(tmp_path))
  with TestClient(app) as client:
    running = client.post("/v1/videos", json={"prompt": "running", "num_frames": 5}).json()
    queued = client.post("/v1/videos", json={"prompt": "queued", "num_frames": 5}).json()
    assert started.wait(2)
    running_job = app.state.videos._jobs[running["id"]]
    queued_job = app.state.videos._jobs[queued["id"]]
    release.set()
  assert running_job.status == "completed"
  assert queued_job.task.cancelled()
  assert video_example.closed


def test_video_task_gate_auth_and_unsupported_operations(example, video_example, tmp_path):
  with TestClient(create_app(example, make_args(tmp_path))) as client:
    response = client.post("/v1/videos", json={"prompt": "not a video model"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_task"
  with TestClient(create_app(video_example, make_args(tmp_path))) as client:
    response = client.post("/v1/images/generations", json={"prompt": "not an image model"})
    assert response.status_code == 400
    response = client.post("/v1/videos/video_missing/remix", json={"prompt": "x"})
    assert response.status_code == 400
    assert client.get("/v1/videos/video_missing").status_code == 404

  with TestClient(create_app(video_example, make_args(tmp_path, api_key="secret"))) as client:
    assert client.post("/v1/videos", json={"prompt": "x"}).status_code == 401
    assert client.get("/v1/videos").status_code == 401
    headers = {"Authorization": "Bearer secret"}
    response = client.post("/v1/videos", json={"prompt": "x", "num_frames": 5}, headers=headers)
    video_id = response.json()["id"]
    assert client.get(f"/v1/videos/{video_id}").status_code == 401
    wait_for_terminal(client, video_id, headers=headers)
    assert client.get(f"/v1/videos/{video_id}/content").status_code == 401
    assert client.get(f"/v1/videos/{video_id}/content", headers=headers).status_code == 200
    assert client.delete(f"/v1/videos/{video_id}").status_code == 401
    assert client.delete(f"/v1/videos/{video_id}", headers=headers).status_code == 200


def test_openai_typed_video_accepts_standard_wire_metadata(video_example, tmp_path):
  video_example.pipe.vae_scale_factor_temporal = None
  args = make_args(tmp_path, served_model_name="sora-2")
  with TestClient(create_app(video_example, args)) as client:
    response = client.post(
      "/v1/videos",
      json={
        "model": "sora-2",
        "prompt": "typed",
        "size": "720x1280",
        "num_frames": 4,
        "fps": 1,
      },
    )
    assert response.status_code == 200, response.text
    typed = Video.model_validate(response.json())
    assert typed.model == "sora-2"
    assert typed.size == "720x1280"
    assert typed.seconds == "4"
    wait_for_terminal(client, typed.id)
