// EXL3 trellis format primitives shared by the host reference and the gfx1151
// HIP kernels: the mul1 codebook and the per-lane bitstream windows across all
// 11 canonical ExLlamaV3 bitrates (1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0,
// 6.0, 7.0 and 8.0 bpw, parameterized by k2 = round(2 * bpw)).
//
// Adapted from qwen38-flash-next-exl3-gufo-extension (MIT, Copyright 2026 gufo
// contributors) and Crucible (Apache-2.0, Copyright 2026 jaedync). The EXL3
// mul1 format is ExLlamaV3's (MIT, Copyright 2025 Turboderp).
// See THIRD_PARTY_NOTICES.md.
#ifndef NEMOCHONK_EXL3_FORMAT_HPP_
#define NEMOCHONK_EXL3_FORMAT_HPP_

#include <cstdint>

#if defined(__HIPCC__)
#define GUFO_EXL3_HD __host__ __device__ __attribute__((always_inline))
#define GUFO_EXL3_UNROLL _Pragma("unroll")
#else
#define GUFO_EXL3_HD __attribute__((always_inline))
#define GUFO_EXL3_UNROLL
#endif

namespace gufo::ext::nemochonk_exl3 {

/// Presence marker of the mul1 codebook (`<name>.mul1`, I32 scalar).
inline constexpr std::uint32_t kMul1 = 0x83DCD12DU;
/// Output and input transforms are block-diagonal 128-point Hadamards.
inline constexpr std::uint32_t kHadamardSize = 128;
/// 1 / sqrt(128), the orthonormal Hadamard scale.
inline constexpr float kHadamardNorm = 0.088388347648F;
/// Supported half-bit units k2 = round(2 * bpw) of linear tiles.
inline constexpr int kMinTileK2 = 2;   // 1.0 bpw
inline constexpr int kMaxTileK2 = 16;  // 8.0 bpw

/// True iff k2 is one of ExLlamaV3's 11 legal mul1 bitrates:
/// {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0, 7.0, 8.0} bpw.
[[nodiscard]] GUFO_EXL3_HD constexpr bool IsValidK2(int k2) noexcept {
  return (k2 >= 2 && k2 <= 8) || k2 == 10 || k2 == 12 || k2 == 14 || k2 == 16;
}

/// uint16 words of one 16x16 tile at half-bit width k2: 8 * k2.
[[nodiscard]] GUFO_EXL3_HD constexpr int TileUint16Words(int k2) noexcept {
  return 8 * k2;
}

/// uint32 dwords of one 16x16 tile at half-bit width k2: 4 * k2.
[[nodiscard]] GUFO_EXL3_HD constexpr int TileDwords(int k2) noexcept {
  return 4 * k2;
}

/// Cumulative end-bit offset (1..128*k2) of ring step i (0..255).
/// Even steps advance by floor(k2 / 2) bits and odd steps by ceil(k2 / 2) bits.
[[nodiscard]] GUFO_EXL3_HD constexpr int StepEndBits(int k2, int i) noexcept {
  return ((i + 1) >> 1) * k2 + (((i & 1) == 0) ? (k2 >> 1) : 0);
}

/// Number of raw tile dwords one lane loads for 8 consecutive ring steps.
/// For k2 <= 12 (<= 6.0 bpw), 7*k <= 42 so 42 + 16 = 58 bits fits in 3 dwords;
/// for k2 in {14, 16} (7.0, 8.0 bpw), 56 + 16 = 72 bits spans 4 dwords.
[[nodiscard]] GUFO_EXL3_HD constexpr int LaneLoadDwords(int k2) noexcept {
  return k2 <= 12 ? 3 : 4;
}

/// Bits of the fp16 codebook value of a 16-bit trellis state:
/// fma(1024 + bytesum(state * kMul1), 0x1eee, 0xc931) with one fp16 rounding.
GUFO_EXL3_HD inline std::uint32_t Mul1ByteSum(std::uint32_t state) {
  const std::uint32_t p = (state & 0xFFFFU) * kMul1;
  return (p & 255U) + ((p >> 8) & 255U) + ((p >> 16) & 255U) + (p >> 24);
}

/// Host-side fp16 helpers (the device uses native half arithmetic).
[[nodiscard]] inline float HalfToFloat(std::uint16_t h) noexcept {
  const std::uint32_t sign = static_cast<std::uint32_t>(h & 0x8000U) << 16;
  std::uint32_t exp = (h >> 10) & 0x1FU;
  std::uint32_t man = h & 0x3FFU;
  std::uint32_t bits = 0;
  if (exp == 0) {
    if (man == 0) {
      bits = sign;
    } else {
      exp = 127 - 15 + 1;
      while ((man & 0x400U) == 0) {
        man <<= 1;
        --exp;
      }
      man &= 0x3FFU;
      bits = sign | (exp << 23) | (man << 13);
    }
  } else if (exp == 31) {
    bits = sign | 0x7F800000U | (man << 13);
  } else {
    bits = sign | ((exp + 127 - 15) << 23) | (man << 13);
  }
  float f = 0.0F;
  __builtin_memcpy(&f, &bits, sizeof(f));
  return f;
}

/// Round-to-nearest-even float to fp16 bits.
[[nodiscard]] inline std::uint16_t FloatToHalf(float f) noexcept {
  std::uint32_t x = 0;
  __builtin_memcpy(&x, &f, sizeof(x));
  const std::uint32_t sign = (x >> 16) & 0x8000U;
  const std::uint32_t abs = x & 0x7FFFFFFFU;
  if (abs >= 0x7F800000U) {
    return static_cast<std::uint16_t>(sign | 0x7C00U |
                                      (abs > 0x7F800000U ? 0x200U : 0U));
  }
  if (abs >= 0x477FF000U) {
    return static_cast<std::uint16_t>(sign | 0x7C00U);
  }
  if (abs < 0x38800000U) {
    if (abs < 0x33000000U) {
      return static_cast<std::uint16_t>(sign);
    }
    const std::uint32_t e = abs >> 23;
    const std::uint32_t m = (abs & 0x7FFFFFU) | 0x800000U;
    const std::uint32_t shift = 126 - e;
    std::uint32_t h = m >> shift;
    const std::uint32_t rem = m & ((1U << shift) - 1U);
    const std::uint32_t half = 1U << (shift - 1);
    if (rem > half || (rem == half && (h & 1U))) {
      ++h;
    }
    return static_cast<std::uint16_t>(sign | h);
  }
  std::uint32_t h = ((abs >> 13) - (112U << 10));
  const std::uint32_t rem = abs & 0x1FFFU;
  if (rem > 0x1000U || (rem == 0x1000U && (h & 1U))) {
    ++h;
  }
  return static_cast<std::uint16_t>(sign | h);
}

/// Exact codebook value of a 16-bit trellis state as float (host reference).
[[nodiscard]] inline float Mul1Value(std::uint32_t state) noexcept {
  const double h = 1024.0 + static_cast<double>(Mul1ByteSum(state));
  const double inv = static_cast<double>(HalfToFloat(0x1EEE));
  const double bias = static_cast<double>(HalfToFloat(0xC931));
  return HalfToFloat(FloatToHalf(static_cast<float>(h * inv + bias)));
}

/// v_alignbit_b32: the low 32 bits of (hi:lo) >> (s mod 32).
GUFO_EXL3_HD inline std::uint32_t AlignBit(std::uint32_t hi, std::uint32_t lo,
                                           std::uint32_t s) {
#if defined(__HIP_DEVICE_COMPILE__)
  return __builtin_amdgcn_alignbit(hi, lo, s);
#else
  return static_cast<std::uint32_t>(
      ((static_cast<std::uint64_t>(hi) << 32) | lo) >> (s & 31U));
#endif
}

/// Lane-invariant geometry of lane t's 8-state window inside a tile ring.
/// Lane t owns ring positions 8t..8t+7 (8t is always even).
template<int K2>
struct LaneWindow {
  static_assert(IsValidK2(K2));
  int d0;     ///< first dword (ring index) of the 3- or 4-dword window
  int shift;  ///< 1..32: the lane's first state bit is bit `shift` of w0:w1
  GUFO_EXL3_HD explicit LaneWindow(int t) {
    constexpr int kDwords = TileDwords(K2);
    const int s = StepEndBits(K2, 8 * t) - 16;
    const int dw = (s - 1 >= 0) ? (s - 1) / 32 : -((32 - s) / 32);
    d0 = ((dw % kDwords) + kDwords) % kDwords;
    shift = s - dw * 32;
  }
};

/// Unpacks lane t's 8 trellis states (low 16 bits of st[j]; higher bits
/// unmasked) across integer and half-bit widths K2 in {2..16}.
template<int K2>
GUFO_EXL3_HD inline void LaneStates(std::uint32_t w0, std::uint32_t w1,
                                    std::uint32_t w2, std::uint32_t w3,
                                    int shift, std::uint32_t st[8]) {
  static_assert(IsValidK2(K2));
  const std::uint32_t a0 = AlignBit(w0, w1, 32 - shift);
  const std::uint32_t a1 = AlignBit(w1, w2, 32 - shift);
  [[maybe_unused]] std::uint32_t a2 = 0U;
  if constexpr (K2 > 12) {
    a2 = AlignBit(w2, w3, 32 - shift);
  }
  GUFO_EXL3_UNROLL
  for (int j = 0; j < 8; ++j) {
    constexpr int kFirstStep = K2 >> 1;
    const int end = StepEndBits(K2, j) - kFirstStep + 16;
    if (end <= 32) {
      st[j] = a0 >> (32 - end);
    } else if (end <= 64) {
      st[j] = AlignBit(a0, a1, 64 - end);
    } else {
      st[j] = AlignBit(a1, a2, 96 - end);
    }
  }
}

/// Element (row, col) of a 16x16 tile that ring position i reconstructs.
GUFO_EXL3_HD inline void TilePosition(int i, int* row, int* col) {
  const int t = i >> 3;
  const int j = i & 7;
  const int r0 = 2 * (t % 4);
  const int c0 = t / 4;
  *row = r0 + (j & 1) + ((j & 2) != 0 ? 8 : 0);
  *col = c0 + ((j & 4) != 0 ? 8 : 0);
}

}  // namespace gufo::ext::nemochonk_exl3

#endif  // NEMOCHONK_EXL3_FORMAT_HPP_
