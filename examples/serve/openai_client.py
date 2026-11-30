"""Generate or edit images with the OpenAI SDK and cache_dit.serve."""

from __future__ import annotations

import argparse
import base64
import os
from contextlib import ExitStack
from pathlib import Path
from urllib.request import Request, urlopen

from openai import OpenAI
from openai.types.images_response import ImagesResponse


def parse_args() -> argparse.Namespace:
  """Parse options for text-to-image and single/multi-image editing.

  :returns: Parsed client arguments.
  """

  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--base-url",
                      default=os.getenv("CACHE_DIT_BASE_URL", "http://127.0.0.1:8000/v1"))
  parser.add_argument("--api-key", default=os.getenv("CACHE_DIT_API_KEY", "not-needed"))
  parser.add_argument("--model", default="flux", help="Model id returned by GET /v1/models.")
  parser.add_argument("--prompt", default="A cat holding a sign that says hello world")
  parser.add_argument(
    "--image",
    action="append",
    type=Path,
    default=[],
    help="Input image for /v1/images/edits. Repeat for multi-image editing; omit for T2I.",
  )
  parser.add_argument("--size", default="1024x1024")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--steps",
                      type=int,
                      default=None,
                      help="Optional num_inference_steps override.")
  parser.add_argument("--response-format", choices=("b64_json", "url"), default="b64_json")
  parser.add_argument("--output-format", choices=("png", "jpeg", "webp"), default="jpeg")
  parser.add_argument("--output", type=Path, default=Path("serve-output.jpg"))
  return parser.parse_args()


def save_image(response: ImagesResponse, output: Path, api_key: str) -> None:
  """Decode or download the first image and save it.

  :param response: OpenAI-compatible images response.
  :param output: Destination image path.
  :param api_key: Bearer token used for authenticated URL downloads.
  """

  item = response.data[0]
  if item.b64_json is not None:
    content = base64.b64decode(item.b64_json)
  elif item.url is not None:
    request = Request(item.url, headers={"Authorization": f"Bearer {api_key}"})
    with urlopen(request, timeout=60) as remote:
      content = remote.read()
  else:
    raise ValueError("The response contains neither b64_json nor url.")
  output.parent.mkdir(parents=True, exist_ok=True)
  output.write_bytes(content)
  print(f"Saved image to {output}")


def main() -> None:
  """Send one generation or editing request to cache_dit.serve."""

  args = parse_args()
  client = OpenAI(base_url=args.base_url, api_key=args.api_key)
  extra_body = {"seed": args.seed, "output_format": args.output_format}
  if args.steps is not None:
    extra_body["num_inference_steps"] = args.steps

  if not args.image:
    response = client.images.generate(
      model=args.model,
      prompt=args.prompt,
      size=args.size,
      response_format=args.response_format,
      extra_body=extra_body,
    )
  else:
    with ExitStack() as stack:
      images = [stack.enter_context(path.open("rb")) for path in args.image]
      response = client.images.edit(
        model=args.model,
        prompt=args.prompt,
        image=images if len(images) > 1 else images[0],
        size=args.size,
        response_format=args.response_format,
        extra_body=extra_body,
      )
  save_image(response, args.output, args.api_key)


if __name__ == "__main__":
  main()
