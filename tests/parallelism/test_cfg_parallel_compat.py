"""Dependency contracts must fail before CFG hooks or process groups are created."""

import inspect
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch


def test_shared_similarity_keeps_upstream_signature():
  from cache_dit.caching.cache_contexts import CachedContextManager

  # CFG parallelism must live in the dedicated method; downstream frameworks
  # patch the shared `similarity` with the upstream signature.
  assert "process_group" not in inspect.signature(CachedContextManager.similarity).parameters
  assert "process_group" in inspect.signature(CachedContextManager.can_cache).parameters
  assert hasattr(CachedContextManager, "cfg_parallel_similarity")


class _LegacyQwen(torch.nn.Module):

  def forward(self,
              hidden_states,
              encoder_hidden_states=None,
              txt_seq_lens=None,
              return_dict=False):
    return (hidden_states, )


class _MaskQwen(torch.nn.Module):

  def forward(self,
              hidden_states,
              encoder_hidden_states=None,
              encoder_hidden_states_mask=None,
              return_dict=False):
    return (hidden_states, )


class QwenImagePipeline:

  def __init__(self, model):
    self.transformer = model
    self.scheduler = SimpleNamespace(step=lambda *args, **kwargs: None)

  def prepare_latents(self):
    return torch.zeros(1)

  def encode_prompt(self):
    return torch.zeros(1, 1, 1), None


def test_legacy_qwen_contract_rejected_before_mutation():
  from cache_dit.distributed.cfg_parallel import validate_cfg_parallel_pipeline

  pipe = QwenImagePipeline(_LegacyQwen())
  forward = pipe.transformer.forward
  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=2), \
       patch("torch.distributed.new_group") as new_group:
    with pytest.raises(ValueError, match="legacy txt_seq_lens"):
      validate_cfg_parallel_pipeline(pipe)
    new_group.assert_not_called()
  assert pipe.transformer.forward == forward
  assert not hasattr(pipe, "_cache_dit_cfg_parallel_handle")


def test_mask_based_qwen_contract_accepts_supported_entrypoint():
  from cache_dit.distributed.cfg_parallel import validate_cfg_parallel_pipeline

  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=2), \
       patch("torch.distributed.new_group") as new_group:
    validate_cfg_parallel_pipeline(QwenImagePipeline(_MaskQwen()))
    new_group.assert_not_called()


def test_nested_cfg_cp_mesh_requires_supported_torch_before_mutation():
  from cache_dit import ParallelismConfig
  from cache_dit.distributed.cfg_parallel import validate_cfg_parallel_pipeline

  config = ParallelismConfig(cfg_size=2, ulysses_size=2)
  pipe = QwenImagePipeline(_MaskQwen())
  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=4), \
       patch("torch.__version__", "2.9.1"), \
       patch("torch.distributed.new_group") as new_group:
    with pytest.raises(RuntimeError, match="PyTorch >= 2.10"):
      validate_cfg_parallel_pipeline(pipe, config)
    new_group.assert_not_called()
  assert config._mesh is None


@pytest.mark.parametrize("spelling", ["keyword", "legacy", "deferred"])
def test_auto_probe_rejected_before_cfg_groups_or_hooks(spelling):
  from cache_dit import AutoBlockAdapter, BlockAdapter, DBCacheConfig, ParallelismConfig, enable_cache

  pipe = QwenImagePipeline(_MaskQwen())
  forward = pipe.transformer.forward
  config = ParallelismConfig(cfg_size=2)
  target = pipe
  if spelling == "legacy":
    target = BlockAdapter(pipe=pipe, auto=True, skip_post_init=True)
  elif spelling == "deferred":
    target = AutoBlockAdapter(pipe=pipe)
  with patch.object(config, "_maybe_init_cfg_meshes") as init_mesh, \
       patch("torch.distributed.new_group") as new_group:
    with pytest.raises(ValueError, match="auto=True block probing"):
      enable_cache(target,
                   cache_config=DBCacheConfig(),
                   parallelism_config=config,
                   auto=spelling == "keyword")
    init_mesh.assert_not_called()
    new_group.assert_not_called()
  assert pipe.transformer.forward == forward
  assert not hasattr(pipe, "_cache_dit_cfg_parallel_handle")


@pytest.mark.parametrize("from_config", [False, True])
def test_cli_rejects_auto_cfg_before_model_loading(from_config):
  from cache_dit import ParallelismConfig
  from cache_dit.cli.parallel import _validate_cfg_parallel_args

  args = SimpleNamespace(auto=True, cfg_parallel_size=1 if from_config else 2)
  config = ParallelismConfig(cfg_size=2) if from_config else None
  with pytest.raises(ValueError, match="--auto block probing"):
    _validate_cfg_parallel_args(args, config)


@pytest.mark.parametrize("incompatible", ["sea", "soft", "modifier", "adapter_modifier", "block"])
def test_invalid_cfg_cache_does_not_allocate_mesh(incompatible):
  from cache_dit import BlockAdapter, DBCacheConfig, ParallelismConfig, ParamsModifier, enable_cache

  pipe = BlockAdapter(pipe=QwenImagePipeline(_MaskQwen()), skip_post_init=True)
  config = ParallelismConfig(cfg_size=2)
  cache = DBCacheConfig(enable_seacache=incompatible == "sea",
                        enable_softcache=incompatible == "soft")
  modifier = ParamsModifier(cache_config=DBCacheConfig(enable_separate_cfg=True))
  args = {}
  if incompatible == "block":
    args["mode"] = "block"
  elif incompatible == "modifier":
    args["params_modifiers"] = modifier
  elif incompatible == "adapter_modifier":
    pipe.params_modifiers = modifier
    args["params_modifiers"] = ParamsModifier()
  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=2), \
       patch.object(config, "_maybe_init_cfg_meshes") as init_mesh:
    with pytest.raises(ValueError, match="SeaCache or SoftCache|must not enable|requires DBCache"):
      enable_cache(pipe, cache_config=cache, parallelism_config=config, **args)
    init_mesh.assert_not_called()
  assert config._mesh is None
  assert cache.mode == DBCacheConfig().mode


@pytest.mark.parametrize("source", ["wrapper", "kept"])
@pytest.mark.parametrize("bad",
                         [dict(enable_seacache=True),
                          dict(enable_softcache=True),
                          dict(mode="v2")])
def test_cfg_checks_all_installed_contexts_before_mesh(source, bad):
  from cache_dit import BlockAdapter, DBCacheConfig, ParallelismConfig, enable_cache

  pipe = QwenImagePipeline(_MaskQwen())
  adapter = BlockAdapter(pipe=pipe, skip_post_init=True)
  config = ParallelismConfig(cfg_size=2, tp_size=2)
  contexts = (["first", "second"], [{
    "cache_config": DBCacheConfig()
  }, {
    "cache_config": DBCacheConfig(**bad)
  }], [])
  if source == "wrapper":
    pipe._cache_dit_call_wrapper = SimpleNamespace(_cache_dit_contexts=contexts)
  else:
    pipe._cache_dit_kept_contexts = contexts
  with patch("torch.distributed.is_initialized", return_value=True), \
       patch("torch.distributed.get_world_size", return_value=4), \
       patch.object(config, "_maybe_init_cfg_meshes") as init_mesh:
    with pytest.raises(ValueError, match="SeaCache or SoftCache|mode=v1"):
      enable_cache(adapter, parallelism_config=config)
    init_mesh.assert_not_called()
  assert contexts[1][0]["cache_config"].enable_separate_cfg is None


def test_cfg_rejects_async_ulysses():
  from cache_dit import ParallelismConfig
  from cache_dit.cli.parallel import _validate_cfg_parallel_args

  with pytest.raises(ValueError, match="requires synchronous Ulysses"):
    ParallelismConfig(cfg_size=2, ulysses_size=2, ulysses_async=True)
  with pytest.raises(ValueError, match="requires synchronous Ulysses"):
    _validate_cfg_parallel_args(SimpleNamespace(cfg_parallel_size=2, ulysses_async=True))


def test_cli_rejects_resolved_svdq_auto_compile():
  from cache_dit.cli.parallel import _validate_cfg_parallel_args

  args = SimpleNamespace(cfg_parallel_size=2, svdq_kwargs={"few_shot_auto_compile": True})
  with pytest.raises(ValueError, match="few_shot_auto_compile"):
    _validate_cfg_parallel_args(args)
  args.svdq_kwargs["few_shot_auto_compile"] = False
  assert _validate_cfg_parallel_args(args) == 2
