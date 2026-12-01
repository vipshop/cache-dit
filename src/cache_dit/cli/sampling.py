"""Shared generate/serve sampling parameter resolution."""

from ..config_specs import pairs_parser, resolve_sampling_params

parse_sampling_params = pairs_parser(
  "--sampling-params",
  "'height=1024,width=1024,steps=28'",
  allow_empty=False,
)

_SAMPLING_DEFAULTS = {
  "height": None,
  "width": None,
  "input_height": None,
  "input_width": None,
  "num_inference_steps": None,
  "num_frames": None,
  "seed": None,
  "saved_fps": 8,
  "negative_prompt": None,
  "skip_negative_prompt": False,
  "generator_device": None,
}


def _resolve_cli_sampling(args) -> None:
  """Resolve sampling options into the legacy fields consumed by examples.

  :param args: Parsed CLI namespace updated in place.
  """
  for key, value in _SAMPLING_DEFAULTS.items():
    setattr(args, key, value)
  resolved = resolve_sampling_params(args.sampling_params)
  for key, value in resolved["values"].items():
    setattr(args, key, value)
  extras = dict(getattr(args, "extra_input_kwargs", None) or {})
  extras.update(resolved["extra_input_kwargs"])
  args.extra_input_kwargs = extras or None
