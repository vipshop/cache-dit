"""Miscellaneous optimization options not owned by another params family."""

from ..config_specs import EXTRA_PARAM_SPECS, pairs_parser, resolve_param_pairs

parse_extra_params = pairs_parser(
  "--extra-config",
  "'vae_tiling=true,vae_slicing=false'",
  allow_empty=False,
)


def _resolve_cli_extra(args) -> None:
  """Resolve extra optimization options into existing internal fields.

  :param args: Parsed CLI namespace updated in place.
  """
  fields = resolve_param_pairs(args.extra_params, EXTRA_PARAM_SPECS, "--extra-config")
  args.vae_tiling = bool(fields.get("vae_tiling", False))
  args.vae_slicing = bool(fields.get("vae_slicing", False))
