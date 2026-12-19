#pragma once

#include <cstddef>
#include <cstdint>

#include <cuda_bf16.h>
#include <cuda_fp16.h>

#include <cutlass/numeric_conversion.h>
#include <cutlass/numeric_types.h>

namespace cache_dit::fp6 {

constexpr int kSFVec = 32;
constexpr int kRowBlock = 128;
constexpr int kSFVecPerBlk = 4;
constexpr int kSFAtomBytes = kRowBlock * kSFVecPerBlk;
constexpr float kE2M3Max = 7.5f;

// Canonical CUTLASS Sm1xxBlockScaledConfig<32> byte offset for the scale of logical row ``mn``
// and 32-element group ``grp``. ``nKtile`` is K / 128.
__host__ __device__ constexpr int sf_byte_offset(int mn, int grp, int nKtile) {
  return (mn / kRowBlock) * (nKtile * kSFAtomBytes) + (grp / kSFVecPerBlk) * kSFAtomBytes +
         (mn % 32) * 16 + ((mn / 32) % 4) * 4 + (grp % kSFVecPerBlk);
}

// Bytes needed for the canonical scale buffer of ``mn`` logical rows and ``k`` channels.
__host__ __device__ constexpr size_t sf_buffer_bytes(int mn, int k) {
  return static_cast<size_t>((mn + kRowBlock - 1) / kRowBlock) * (k / 128) * kSFAtomBytes;
}

// Smallest UE8M0 code whose scale keeps a 32-wide block inside [-7.5, 7.5]; zero blocks use 127.
__device__ __forceinline__ uint8_t e2m3_sf_code(float amax) {
  const float target = amax / kE2M3Max;
  if (!(target > 0.0f)) {
    return 127;
  }
  int exponent = 0;
  const float mantissa = frexpf(target, &exponent);
  const int shift = mantissa == 0.5f ? exponent - 1 : exponent;
  const int code = shift + 127;
  return static_cast<uint8_t>(code < 1 ? 1 : (code > 254 ? 254 : code));
}

// FP32 multiplier 2^(code-127) and reciprocal 2^(127-code) directly from the exponent bits.
__device__ __forceinline__ float ue8m0_scale(uint8_t code) {
  return __uint_as_float(static_cast<uint32_t>(code) << 23);
}

__device__ __forceinline__ float ue8m0_inverse(uint8_t code) {
  return __uint_as_float(static_cast<uint32_t>(254 - code) << 23);
}

// Convert four FP32 values to E2M3 (round-to-nearest saturating) and pack them into three bytes,
// matching the OCP little-endian 24-bit code stream.
__device__ __forceinline__ void pack_e2m3x4(uint8_t* dst, float const* values, float inv_scale) {
  cutlass::Array<float, 4> source;
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    source[i] = values[i] * inv_scale;
  }
  auto codes =
    cutlass::NumericArrayConverter<cutlass::detail::float_e2m3_unpack8bits_t, float, 4,
                                   cutlass::FloatRoundStyle::round_to_nearest>()(source);
  const uint32_t w = *reinterpret_cast<uint32_t const*>(codes.data());
  const uint32_t packed =
    (w & 0x3Fu) | ((w >> 8 & 0x3Fu) << 6) | ((w >> 16 & 0x3Fu) << 12) |
    ((w >> 24 & 0x3Fu) << 18);
  dst[0] = static_cast<uint8_t>(packed & 0xFFu);
  dst[1] = static_cast<uint8_t>((packed >> 8) & 0xFFu);
  dst[2] = static_cast<uint8_t>((packed >> 16) & 0xFFu);
}

// Quantize and pack sixteen FP32 values into twelve bytes (three aligned u32 stores).
__device__ __forceinline__ void store_e2m3x16(uint8_t* dst, float const* values,
                                              float inv_scale) {
  uint32_t packed[4];
#pragma unroll
  for (int quarter = 0; quarter < 4; ++quarter) {
    cutlass::Array<float, 4> source;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      source[i] = values[quarter * 4 + i] * inv_scale;
    }
    auto codes =
      cutlass::NumericArrayConverter<cutlass::detail::float_e2m3_unpack8bits_t, float, 4,
                                     cutlass::FloatRoundStyle::round_to_nearest>()(source);
    const uint32_t w = *reinterpret_cast<uint32_t const*>(codes.data());
    packed[quarter] = (w & 0x3Fu) | ((w >> 8 & 0x3Fu) << 6) | ((w >> 16 & 0x3Fu) << 12) |
                      ((w >> 24 & 0x3Fu) << 18);
  }
  const uint32_t w0 = packed[0], w1 = packed[1], w2 = packed[2], w3 = packed[3];
  reinterpret_cast<uint32_t*>(dst)[0] = w0 | ((w1 & 0xFFu) << 24);
  reinterpret_cast<uint32_t*>(dst)[1] = (w1 >> 8) | ((w2 & 0xFFFFu) << 16);
  reinterpret_cast<uint32_t*>(dst)[2] = (w2 >> 16) | (w3 << 8);
}

// Exact FP32 value of one 6-bit E2M3 code (sign bit 5, two exponent bits, three mantissa bits).
__device__ __forceinline__ float decode_e2m3(uint8_t code) {
  const int exp = (code >> 3) & 0x3;
  const int mant = code & 0x7;
  float mag;
  if (exp == 0) {
    mag = static_cast<float>(mant) * 0.125f;
  } else if (exp == 1) {
    mag = static_cast<float>(8 + mant) * 0.125f;
  } else if (exp == 2) {
    mag = static_cast<float>(8 + mant) * 0.25f;
  } else {
    mag = static_cast<float>(8 + mant) * 0.5f;
  }
  return (code & 0x20u) ? -mag : mag;
}

}  // namespace cache_dit::fp6
