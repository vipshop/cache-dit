"""Send concurrent text-to-image requests to cache_dit.serve."""

from __future__ import annotations

import argparse
import asyncio
import base64
import os
from pathlib import Path

from openai import AsyncOpenAI


def parse_args() -> argparse.Namespace:
  """Parse concurrent text-to-image client options.

  :returns: Parsed client arguments.
  """

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--base-url",
                      default=os.getenv("CACHE_DIT_BASE_URL", "http://127.0.0.1:8000/v1"))
  parser.add_argument("--api-key", default=os.getenv("CACHE_DIT_API_KEY", "not-needed"))
  parser.add_argument("--model", default="flux")
  parser.add_argument("--prompt", default="A cat holding a sign that says hello world")
  parser.add_argument("--size", default="1024x1024")
  parser.add_argument("--seed", type=int, default=0, help="Seed of the first request.")
  parser.add_argument("--steps", type=int, default=None)
  parser.add_argument("--output-format", choices=("png", "jpeg", "webp"), default="jpeg")
  parser.add_argument("--requests", type=int, default=3)
  parser.add_argument("--output-dir", type=Path, default=Path("outputs/serve-client"))
  args = parser.parse_args()
  if args.requests < 1:
    parser.error("--requests must be at least 1.")
  return args


async def generate_one(client: AsyncOpenAI, args: argparse.Namespace, index: int) -> Path:
  """Generate and save one image using a deterministic per-request seed.

  :param client: Asynchronous OpenAI client.
  :param args: Shared client options.
  :param index: Zero-based request index.
  :returns: Saved image path.
  """

  extra_body = {"seed": args.seed + index, "output_format": args.output_format}
  if args.steps is not None:
    extra_body["num_inference_steps"] = args.steps
  response = await client.images.generate(
    model=args.model,
    prompt=args.prompt,
    size=args.size,
    response_format="b64_json",
    extra_body=extra_body,
  )
  extension = "jpg" if args.output_format == "jpeg" else args.output_format
  output = args.output_dir / f"image-{index}.{extension}"
  output.write_bytes(base64.b64decode(response.data[0].b64_json))
  return output


async def main() -> None:
  """Issue several requests concurrently and print their output paths."""

  args = parse_args()
  args.output_dir.mkdir(parents=True, exist_ok=True)
  async with AsyncOpenAI(base_url=args.base_url, api_key=args.api_key) as client:
    outputs = await asyncio.gather(*(generate_one(client, args, index)
                                     for index in range(args.requests)))
  for output in outputs:
    print(f"Saved image to {output}")


if __name__ == "__main__":
  asyncio.run(main())
