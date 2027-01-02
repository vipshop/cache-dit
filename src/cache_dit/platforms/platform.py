# Adapted from: https://github.com/vllm-project/vllm/tree/main/vllm/platforms
from abc import ABC
from collections.abc import Callable

import torch

CUDA_ALIKE_DEVICE_TYPES = ("cuda", "musa")


FlashAttentionVarlenFunc = Callable[..., object]


def _try_import_flash_attention_provider(
  module_name: str,
) -> FlashAttentionVarlenFunc | None:
  """Load a platform-owned FlashAttention provider without importing it eagerly."""
  try:
    module = __import__(module_name, fromlist=["flash_attn_varlen_func"])
    flash_attn_varlen_func = module.flash_attn_varlen_func
  except (ImportError, AttributeError, OSError, RuntimeError):
    return None
  return flash_attn_varlen_func if callable(flash_attn_varlen_func) else None


def is_cuda_alike_device(device: torch.Tensor | torch.device | str) -> bool:
  """Whether a tensor, device or device string targets CUDA or MUSA.

  This is a device-family test, not a capability check: it does not imply CUDA-only extensions or
  backends are available. Keep those checks explicitly CUDA-only.

  :param device: Tensor, `torch.device`, or device string such as `"cuda:0"` or `"musa"`.
  :returns: True when the device type is `cuda` or `musa`.
  """
  if isinstance(device, torch.Tensor):
    device_type = device.device.type
  elif isinstance(device, torch.device):
    device_type = device.type
  elif isinstance(device, str):
    device_type = device.split(":", 1)[0]
  else:
    return False
  return device_type in CUDA_ALIKE_DEVICE_TYPES


class BasePlatform(ABC):
  device_type: str
  device_control_env_var: str
  dispatch_key: str
  dist_backend: str
  full_dist_backend: str

  @staticmethod
  def empty_cache(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def ipc_collect(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def get_device_name():
    raise NotImplementedError

  @staticmethod
  def device_ctx(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def default_device(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def synchronize(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def device_count(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def is_accelerator_available(*args, **kwargs):
    raise NotImplementedError

  @classmethod
  def is_cuda_alike(cls) -> bool:
    """Whether this platform uses CUDA-compatible device code paths."""
    return cls.device_type in CUDA_ALIKE_DEVICE_TYPES

  @staticmethod
  def current_device(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def reset_peak_memory_stats(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def max_memory_allocated(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def get_device_properties(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def set_device(*args, **kwargs):
    raise NotImplementedError

  @staticmethod
  def get_device_capability(*args, **kwargs):
    raise NotImplementedError

  @classmethod
  def supports_flash_attention(cls) -> bool:
    """Whether the platform supports the CUDA FlashAttention path."""
    return cls.device_type == "cuda"

  @classmethod
  def get_flash_attention_varlen_func(cls) -> FlashAttentionVarlenFunc | None:
    """Return the platform's FlashAttention provider, if one is available."""
    return None

  @classmethod
  def supports_mixed_dtype_mm(cls) -> bool:
    """Whether ``torch.mm`` accepts mixed input dtypes with ``out_dtype``."""
    return cls.device_type == "cuda"

  @classmethod
  def supports_packed_nvfp4(cls) -> bool:
    """Whether the packed NVFP4/FlashInfer path is available."""
    return cls.device_type == "cuda"


class CpuPlatform(BasePlatform):
  device_type: str = "cpu"
  dispatch_key: str = "CPU"
  device_control_env_var = "CPU_VISIBLE_MEMORY_NODES"
  dist_backend: str = "gloo"
  full_dist_backend: str = "cpu:gloo"

  @staticmethod
  def default_device():
    return torch.device("cpu")

  @staticmethod
  def get_device_name():
    return "CPU"

  @staticmethod
  def is_accelerator_available():
    return False


class CudaPlatform(BasePlatform):
  device_type: str = "cuda"
  device_control_env_var: str = "CUDA_VISIBLE_DEVICES"
  dispatch_key: str = "CUDA"
  dist_backend: str = "nccl"
  full_dist_backend: str = "cuda:nccl"

  @classmethod
  def get_flash_attention_varlen_func(cls) -> FlashAttentionVarlenFunc | None:
    return _try_import_flash_attention_provider("flash_attn")

  @staticmethod
  def empty_cache():
    torch.cuda.empty_cache()

  @staticmethod
  def ipc_collect():
    torch.cuda.ipc_collect()

  @staticmethod
  def get_device_name():
    return torch.cuda.get_device_name()

  @staticmethod
  def device_ctx(device):
    return torch.cuda.device(device)

  @staticmethod
  def default_device():
    return torch.device("cuda")

  @staticmethod
  def synchronize(device=None):
    torch.cuda.synchronize(device)

  @staticmethod
  def device_count():
    return torch.cuda.device_count()

  @staticmethod
  def is_accelerator_available():
    return torch.cuda.is_available()

  @staticmethod
  def current_device():
    return torch.cuda.current_device()

  @staticmethod
  def reset_peak_memory_stats(device=None):
    return torch.cuda.reset_peak_memory_stats(device)

  @staticmethod
  def max_memory_allocated(device=None):
    return torch.cuda.max_memory_allocated(device)

  @staticmethod
  def get_device_properties(device=None):
    return torch.cuda.get_device_properties(device)

  @staticmethod
  def set_device(device):
    return torch.cuda.set_device(device)

  @staticmethod
  def get_device_capability(device=None):
    return torch.cuda.get_device_capability(device)


class MusaPlatform(BasePlatform):
  device_type: str = "musa"
  device_control_env_var: str = "MUSA_VISIBLE_DEVICES"
  dispatch_key: str = "MUSA"
  dist_backend: str = "mccl"
  full_dist_backend: str = "musa:mccl"

  @classmethod
  def get_flash_attention_varlen_func(cls) -> FlashAttentionVarlenFunc | None:
    """Return MATE's FA3 varlen provider when it is installed."""
    return _try_import_flash_attention_provider("flash_attn_interface")

  @classmethod
  def supports_flash_attention(cls) -> bool:
    """Whether MATE's FA3 provider is installed and callable."""
    return cls.get_flash_attention_varlen_func() is not None

  @staticmethod
  def empty_cache():
    torch.musa.empty_cache()

  @staticmethod
  def ipc_collect():
    if hasattr(torch.musa, "ipc_collect"):
      torch.musa.ipc_collect()

  @staticmethod
  def get_device_name():
    return torch.musa.get_device_name(torch.musa.current_device())

  @staticmethod
  def device_ctx(device):
    return torch.musa.device(device)

  @staticmethod
  def default_device():
    return torch.device("musa")

  @staticmethod
  def synchronize(device=None):
    torch.musa.synchronize(device)

  @staticmethod
  def device_count():
    return torch.musa.device_count()

  @staticmethod
  def is_accelerator_available():
    return torch.musa.is_available()

  @staticmethod
  def current_device():
    return torch.musa.current_device()

  @staticmethod
  def reset_peak_memory_stats(device=None):
    return torch.musa.reset_peak_memory_stats(device)

  @staticmethod
  def max_memory_allocated(device=None):
    return torch.musa.max_memory_allocated(device)

  @staticmethod
  def get_device_properties(device=None):
    return torch.musa.get_device_properties(device)

  @staticmethod
  def set_device(device):
    return torch.musa.set_device(device)

  @staticmethod
  def get_device_capability(device=None):
    return torch.musa.get_device_capability(device)


class NPUPlatform(BasePlatform):
  device_type: str = "npu"
  device_control_env_var: str = "ASCEND_RT_VISIBLE_DEVICES"
  dispatch_key: str = "PrivateUse1"
  dist_backend: str = "hccl"
  full_dist_backend: str = "npu:hccl"

  @staticmethod
  def empty_cache():
    torch.npu.empty_cache()

  @staticmethod
  def ipc_collect():
    """torch.npu.ipc_collect() is not implemented yet."""
    pass

  @staticmethod
  def get_device_name():
    return torch.npu.get_device_name()

  @staticmethod
  def device_ctx(device):
    return torch.npu.device(device)

  @staticmethod
  def default_device():
    return torch.device("npu")

  @staticmethod
  def synchronize(device=None):
    torch.npu.synchronize(device)

  @staticmethod
  def device_count():
    return torch.npu.device_count()

  @staticmethod
  def is_accelerator_available():
    return torch.npu.is_available()

  @staticmethod
  def current_device():
    return torch.npu.current_device()

  @staticmethod
  def reset_peak_memory_stats(device=None):
    return torch.npu.reset_peak_memory_stats(device)

  @staticmethod
  def max_memory_allocated(device=None):
    return torch.npu.max_memory_allocated(device)

  @staticmethod
  def get_device_properties(device=None):
    return torch.npu.get_device_properties(device)

  @staticmethod
  def set_device(device):
    return torch.npu.set_device(device)
