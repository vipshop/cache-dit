"""Quantization of pipeline components outside the denoising transformer."""

from diffusers import DiffusionPipeline

from ..caching import BlockAdapter
from ..logger import init_logger
from ..utils import parse_text_encoder, resolve_pipe
from .config import QuantizeConfig
from .dispatch import quantize

logger = init_logger(__name__)


def quantize_text_encoder(
  pipe_or_adapter: DiffusionPipeline | BlockAdapter,
  quantize_config: QuantizeConfig,
) -> DiffusionPipeline | BlockAdapter:
  """Quantize the pipeline's primary text encoder in place.

  :param pipe_or_adapter: Pipeline or adapter owning the text encoder.
  :param quantize_config: Validated text-encoder quantization configuration.
  :returns: The input pipeline or adapter with its primary text encoder replaced.
  """
  if quantize_config.quant_type in ("bitsandbytes_4bit", "bnb_4bit"):
    return pipe_or_adapter
  pipe = resolve_pipe(pipe_or_adapter)
  if pipe is None:
    raise ValueError("Text-encoder quantization requires a resolved pipeline.")
  text_encoder, name = parse_text_encoder(pipe)
  if text_encoder is None:
    raise ValueError("Text-encoder quantization was requested, but no primary text encoder exists.")
  logger.info("Quantizing text encoder %s (%s) to %s ...", name, text_encoder.__class__.__name__,
              quantize_config.quant_type)
  quantized = quantize(text_encoder, quantize_config=quantize_config)
  setattr(pipe, name, quantized)
  return pipe_or_adapter
