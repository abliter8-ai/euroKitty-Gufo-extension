#include "exl3/format.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "exl3/reference.hpp"

namespace {

namespace exl3 = gufo::ext::nemochonk_exl3;

constexpr int kAllK2[] = {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16};

template<int K2>
void TestBitrateOnTile(const std::vector<std::uint16_t>& tile16) {
  float ref[256]{};
  exl3::DecodeTile(tile16.data(), K2, ref);

  constexpr int kDwords = exl3::TileDwords(K2);
  std::uint32_t words[kDwords]{};
  for (int d = 0; d < kDwords; ++d) {
    words[d] = static_cast<std::uint32_t>(tile16[2 * d]) |
               (static_cast<std::uint32_t>(tile16[2 * d + 1]) << 16);
  }

  // 1. Test LaneWindow<K2> + LaneStates<K2> across all 32 wave lanes.
  float got[256]{};
  for (int lane = 0; lane < 32; ++lane) {
    const exl3::LaneWindow<K2> win(lane);
    const std::uint32_t w0 = words[win.d0];
    const std::uint32_t w1 = words[(win.d0 + 1) % kDwords];
    const std::uint32_t w2 = words[(win.d0 + 2) % kDwords];
    const std::uint32_t w3 = words[(win.d0 + 3) % kDwords];
    std::uint32_t st[8]{};
    exl3::LaneStates<K2>(w0, w1, w2, w3, win.shift, st);
    for (int j = 0; j < 8; ++j) {
      int r = 0;
      int c = 0;
      exl3::TilePosition(8 * lane + j, &r, &c);
      got[r * 16 + c] = exl3::Mul1Value(st[j] & 0xFFFFU);
    }
  }

  for (int idx = 0; idx < 256; ++idx) {
    if (got[idx] != ref[idx]) {
      std::fprintf(stderr,
                   "LaneStates mismatch at K2=%d idx=%d: got=%g ref=%g\n", K2,
                   idx, got[idx], ref[idx]);
      std::exit(1);
    }
  }

  // 2. Test WMMA A-fragment pair window logic across all 32 lanes (including
  // half-bit boundary shifts such as K2=5 p0=44 -> s=96 -> shift=32).
  constexpr int kBits = 32 * kDwords;
  constexpr int kPairStep = (K2 + 1) >> 1;
  for (int lane = 0; lane < 32; ++lane) {
    const int m = lane & 15;
    const int jsel = (m >= 8 ? 4 : 0) + (lane >= 16 ? 2 : 0);
    for (int q = 0; q < 4; ++q) {
      const int p0 = 8 * (4 * (m & 7) + q) + jsel;
      const int s = ((exl3::StepEndBits(K2, p0) - 16) % kBits + kBits) % kBits;
      const int dw = (s - 1 >= 0) ? (s - 1) / 32 : -1;
      const int d0 = (dw + kDwords) % kDwords;
      const int shift = s - dw * 32;
      const std::uint32_t w_lo = words[d0];
      const std::uint32_t w_hi = words[(d0 + 1) % kDwords];
      const std::uint32_t a = exl3::AlignBit(w_lo, w_hi, 32 - shift);
      const std::uint32_t st0 = (a >> 16) & 0xFFFFU;
      const std::uint32_t st1 = (a >> (16 - kPairStep)) & 0xFFFFU;

      int r0 = 0, c0 = 0, r1 = 0, c1 = 0;
      exl3::TilePosition(p0, &r0, &c0);
      exl3::TilePosition(p0 + 1, &r1, &c1);
      const float v0 = exl3::Mul1Value(st0);
      const float v1 = exl3::Mul1Value(st1);
      if (v0 != ref[r0 * 16 + c0] || v1 != ref[r1 * 16 + c1]) {
        std::fprintf(stderr,
                     "AFragWindow mismatch at K2=%d lane=%d q=%d p0=%d s=%d "
                     "shift=%d: got=(%g,%g) ref=(%g,%g)\n",
                     K2, lane, q, p0, s, shift, v0, v1, ref[r0 * 16 + c0],
                     ref[r1 * 16 + c1]);
        std::exit(1);
      }
    }
  }
}

template<int K2>
void RunBitrateSuite(std::mt19937& rng) {
  const int n16 = exl3::TileUint16Words(K2);
  std::vector<std::uint16_t> tile(static_cast<std::size_t>(n16));

  // Edge patterns + 16 random tiles
  for (int trial = 0; trial < 19; ++trial) {
    for (int i = 0; i < n16; ++i) {
      if (trial == 0) {
        tile[i] = 0x0000U;
      } else if (trial == 1) {
        tile[i] = 0xFFFFU;
      } else if (trial == 2) {
        tile[i] = (i & 1) ? 0xA55AU : 0x5AA5U;
      } else {
        tile[i] = static_cast<std::uint16_t>(rng());
      }
    }
    TestBitrateOnTile<K2>(tile);
  }

  // Test ReconstructFullOutIn vs MatVec at 128x128
  constexpr std::uint32_t kIn = 128;
  constexpr std::uint32_t kOut = 128;
  std::vector<std::uint16_t> trellis(
      static_cast<std::size_t>(kIn / 16) * (kOut / 16) * n16);
  for (auto& w : trellis)
    w = static_cast<std::uint16_t>(rng());
  std::vector<std::uint16_t> suh(kIn), svh(kOut);
  std::uniform_real_distribution<float> sdist(0.5F, 1.5F);
  std::uniform_real_distribution<float> xdist(-1.0F, 1.0F);
  for (auto& h : suh)
    h = exl3::FloatToHalf((rng() & 1) ? sdist(rng) : -sdist(rng));
  for (auto& h : svh)
    h = exl3::FloatToHalf((rng() & 1) ? sdist(rng) : -sdist(rng));
  std::vector<float> x(kIn);
  for (auto& xi : x)
    xi = xdist(rng);

  const exl3::HostLinear hl{trellis.data(), suh.data(), svh.data(),
                            kIn,            kOut,       K2};
  const auto y_mv = exl3::MatVec(hl, x);
  const auto full = exl3::ReconstructFullOutIn(hl);
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (std::uint32_t o = 0; o < kOut; ++o) {
    double s = 0.0;
    for (std::uint32_t i = 0; i < kIn; ++i) {
      s += static_cast<double>(full[static_cast<std::size_t>(o) * kIn + i]) *
           exl3::HalfToFloat(exl3::FloatToHalf(x[i]));
    }
    dot += s * y_mv[o];
    na += s * s;
    nb += static_cast<double>(y_mv[o]) * y_mv[o];
  }
  const double cos = dot / (std::sqrt(na) * std::sqrt(nb));
  if (!(cos > 0.99999)) {
    std::fprintf(stderr, "ReconstructFullOutIn cosine too low for K2=%d: %.8f\n",
                 K2, cos);
    std::exit(1);
  }
}

}  // namespace

int main() {
  for (int k2 : kAllK2) {
    if (!exl3::IsValidK2(k2)) {
      std::fprintf(stderr, "IsValidK2 rejected legal k2=%d\n", k2);
      return 1;
    }
  }
  if (exl3::IsValidK2(0) || exl3::IsValidK2(1) || exl3::IsValidK2(9) ||
      exl3::IsValidK2(11) || exl3::IsValidK2(13) || exl3::IsValidK2(15) ||
      exl3::IsValidK2(17)) {
    std::fprintf(stderr, "IsValidK2 accepted illegal k2\n");
    return 1;
  }

  std::mt19937 rng(0x588ECCU);
  RunBitrateSuite<2>(rng);
  RunBitrateSuite<3>(rng);
  RunBitrateSuite<4>(rng);
  RunBitrateSuite<5>(rng);
  RunBitrateSuite<6>(rng);
  RunBitrateSuite<7>(rng);
  RunBitrateSuite<8>(rng);
  RunBitrateSuite<10>(rng);
  RunBitrateSuite<12>(rng);
  RunBitrateSuite<14>(rng);
  RunBitrateSuite<16>(rng);

  // Verify ClampedRelu2 reference properties.
  if (exl3::ClampedRelu2(-3.0F) != 0.0F) {
    std::fprintf(stderr, "ClampedRelu2(-3) != 0\n");
    return 1;
  }
  const float cr = exl3::ClampedRelu2(1000.0F);
  if (std::fabs(cr - 256.0F) > 1e-3F) {
    std::fprintf(stderr, "ClampedRelu2 saturation expected ~256, got %g\n", cr);
    return 1;
  }

  std::printf("exl3_format_test PASS (all 11 bitrates 1.0..8.0 bpw verified)\n");
  return 0;
}
