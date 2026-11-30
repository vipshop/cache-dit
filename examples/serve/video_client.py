"""Create, poll and download a video with the OpenAI SDK raw-response API."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from openai import OpenAI


def parse_args() -> argparse.Namespace:
  """Parse video client options.

  :returns: Parsed client arguments.
  """
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--base-url",
                      default=os.getenv("CACHE_DIT_BASE_URL", "http://127.0.0.1:8000/v1"))
  parser.add_argument("--api-key", default=os.getenv("CACHE_DIT_API_KEY", "not-needed"))
  parser.add_argument("--model", default="wan2.1_t2v", help="Model id returned by GET /v1/models.")
  parser.add_argument("--prompt", default="A cat walking through a sunny garden")
  parser.add_argument("--size", default=None, help="Actual output size in WxH form.")
  parser.add_argument("--seconds",
                      default=None,
                      help="Requested duration; num_frames is exclusive.")
  parser.add_argument("--num-frames", type=int, default=None)
  parser.add_argument("--fps", type=float, default=None)
  parser.add_argument("--steps", type=int, default=None)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--timeout", type=float, default=3600.0, help="Total polling timeout.")
  parser.add_argument("--poll-interval", type=float, default=1.0)
  parser.add_argument("--output", type=Path, default=Path("serve-output.mp4"))
  return parser.parse_args()


def main() -> None:
  """Run the create, poll and download workflow without typed Sora validation."""
  args = parse_args()
  client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=args.timeout)
  create_kwargs = {"model": args.model, "prompt": args.prompt}
  if args.size is not None:
    create_kwargs["size"] = args.size
  if args.seconds is not None:
    create_kwargs["seconds"] = args.seconds
  extra_body = {"seed": args.seed}
  if args.num_frames is not None:
    extra_body["num_frames"] = args.num_frames
  if args.fps is not None:
    extra_body["fps"] = args.fps
  if args.steps is not None:
    extra_body["num_inference_steps"] = args.steps
  response = client.videos.with_raw_response.create(**create_kwargs, extra_body=extra_body)
  queued = json.loads(response.text)
  video_id = queued["id"]
  print(json.dumps(queued, indent=2), flush=True)

  deadline = time.monotonic() + args.timeout
  while True:
    payload = json.loads(client.videos.with_raw_response.retrieve(video_id).text)
    print(f"status={payload['status']} progress={payload['progress']}", flush=True)
    if payload["status"] == "completed":
      break
    if payload["status"] == "failed":
      raise RuntimeError(f"Video generation failed: {payload['error']}")
    if time.monotonic() >= deadline:
      raise TimeoutError(f"Video {video_id} did not finish within {args.timeout} seconds.")
    time.sleep(args.poll_interval)

  args.output.parent.mkdir(parents=True, exist_ok=True)
  content = client.videos.download_content(video_id, variant="video")
  content.write_to_file(args.output)
  print(json.dumps(payload, indent=2), flush=True)
  print(f"Saved video to {args.output}", flush=True)


if __name__ == "__main__":
  main()
