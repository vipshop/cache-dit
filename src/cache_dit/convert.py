"""Module entry point for quantized diffusion pipeline conversion.

This is equivalent to the ``cache-dit-convert`` console script.
"""

from .quantization.converter import main

if __name__ == "__main__":
  main()
