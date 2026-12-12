"""Offload parameter resolution and compatibility exports."""

from ..config_specs import parse_offload_params, resolve_offload_params
from ..offload.components import (
  _adaln_offload_target_names,
  _append_generic_offload_target,
  _apply_declared_residency,
  _apply_layerwise_cpu_offload,
  _declared_offload_owner,
  _is_text_encoder_offload_target,
  _keep_vision_tower_resident,
  _layerwise_kwargs_for,
  _move_to_device_without_adaln,
  _needs_vision_inputs,
  _resolve_generic_offload_targets,
  _resolve_layerwise_target_arg,
  _resolve_layerwise_target_kwargs,
  _stream_filter_excluding,
  maybe_adaln_host_residency,
  maybe_cpu_offload,
  maybe_generic_module_offload,
  maybe_vae_tiling_or_slicing,
)


def _resolve_cli_offload(args) -> None:
  """Resolve the selected offload mode and all layerwise transfer options.

  :param args: Parsed CLI namespace updated in place.
  """
  fields = resolve_offload_params(args.offload_params)
  mode = fields.get("type")
  args.offload_fields = fields
  args.offload_type = mode
  args.cpu_offload = mode == "cpu_offload"
  args.sequential_cpu_offload = mode == "sequential_cpu_offload"
  args.module_layerwise_cpu_offload = mode == "layerwise"
  args.adaln_host_residency = mode == "adaln_host"
  args.adaln_online = mode == "adaln_online"
  args.offload_text_encoder = fields.get("text")
  args.device_map_balance = mode == "device_map"
  args.layerwise_async_transfer = fields.get("async_transfer", True)
  args.layerwise_transfer_buckets = fields.get("transfer_buckets", 4)
  args.layerwise_prefetch_limit = fields.get("prefetch_limit", False)
  args.layerwise_max_copy_streams = fields.get("max_copy_streams")
  args.layerwise_max_inflight_prefetch_bytes = fields.get("max_inflight_prefetch_bytes")
  args.layerwise_persistent_buckets = fields.get("persistent_buckets", 0)
  args.layerwise_persistent_bins = fields.get("persistent_bins", 1)
  args.layerwise_text_async_transfer = fields.get("text_async_transfer")
  args.layerwise_text_transfer_buckets = fields.get("text_transfer_buckets")
  args.layerwise_text_prefetch_limit = fields.get("text_prefetch_limit")
  args.layerwise_text_max_copy_streams = fields.get("text_max_copy_streams")
  args.layerwise_text_max_inflight_prefetch_bytes = fields.get("text_max_inflight_prefetch_bytes")
  args.layerwise_text_persistent_buckets = fields.get("text_persistent_buckets")
  args.layerwise_text_persistent_bins = fields.get("text_persistent_bins")


__all__ = [
  "parse_offload_params",
  "_adaln_offload_target_names",
  "_append_generic_offload_target",
  "_apply_declared_residency",
  "_apply_layerwise_cpu_offload",
  "_declared_offload_owner",
  "_is_text_encoder_offload_target",
  "_keep_vision_tower_resident",
  "_layerwise_kwargs_for",
  "_move_to_device_without_adaln",
  "_needs_vision_inputs",
  "_resolve_generic_offload_targets",
  "_resolve_layerwise_target_arg",
  "_resolve_layerwise_target_kwargs",
  "_stream_filter_excluding",
  "maybe_adaln_host_residency",
  "maybe_cpu_offload",
  "maybe_generic_module_offload",
  "maybe_vae_tiling_or_slicing",
]
