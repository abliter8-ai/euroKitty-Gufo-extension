#include "exl3/rocm/exl3.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "exl3/format.hpp"
#include "exl3/reference.hpp"

namespace {

namespace exl3 = gufo::ext::nemochonk_exl3;
namespace rocm = gufo::ext::nemochonk_exl3::rocm;

void CheckHip(hipError_t e, const char* what) {
  if (e != hipSuccess) {
    std::fprintf(stderr, "HIP error at %s: %s\n", what, hipGetErrorString(e));
    std::exit(1);
  }
}

std::uint16_t F32ToBf16Host(float x) {
  std::uint32_t u = 0;
  std::memcpy(&u, &x, 4);
  return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

float Bf16ToF32Host(std::uint16_t b) {
  const std::uint32_t u = static_cast<std::uint32_t>(b) << 16;
  float f = 0.0F;
  std::memcpy(&f, &u, 4);
  return f;
}

template<class T>
struct DevBuf {
  T* ptr{nullptr};
  std::size_t count{0};
  explicit DevBuf(std::size_t n) : count(n) {
    if (n > 0)
      CheckHip(hipMalloc(&ptr, n * sizeof(T)), "hipMalloc");
  }
  ~DevBuf() {
    if (ptr != nullptr)
      (void)hipFree(ptr);
  }
  void Upload(const std::vector<T>& h) {
    CheckHip(hipMemcpy(ptr, h.data(), h.size() * sizeof(T),
                       hipMemcpyHostToDevice),
             "Upload");
  }
  std::vector<T> Download() const {
    std::vector<T> h(count);
    CheckHip(hipMemcpy(h.data(), ptr, count * sizeof(T),
                       hipMemcpyDeviceToHost),
             "Download");
    return h;
  }
};

double Cosine(const float* a, const float* b, std::size_t n, float* max_err) {
  double dot = 0.0, na = 0.0, nb = 0.0;
  float me = 0.0F;
  for (std::size_t i = 0; i < n; ++i) {
    dot += static_cast<double>(a[i]) * b[i];
    na += static_cast<double>(a[i]) * a[i];
    nb += static_cast<double>(b[i]) * b[i];
    me = std::max(me, std::fabs(a[i] - b[i]));
  }
  if (max_err != nullptr)
    *max_err = me;
  return dot / (std::sqrt(na) * std::sqrt(nb));
}

struct SynthMatrix {
  std::uint32_t in;
  std::uint32_t out;
  int k2;
  int front;
  std::vector<std::uint16_t> trellis;
  std::vector<std::uint16_t> suh;
  std::vector<std::uint16_t> svh;

  static SynthMatrix Make(std::mt19937& rng, std::uint32_t in,
                          std::uint32_t out, int k2, bool experts) {
    SynthMatrix m{};
    m.in = in;
    m.out = out;
    m.k2 = k2;
    m.front = rocm::Exl3DecodeSplits(in, out, experts);
    m.trellis.resize(static_cast<std::size_t>(in / 16) * (out / 16) *
                     exl3::TileUint16Words(k2));
    for (auto& v : m.trellis)
      v = static_cast<std::uint16_t>(rng());
    std::uniform_real_distribution<float> sd(0.4F, 1.2F);
    m.suh.resize(in);
    m.svh.resize(out);
    for (auto& v : m.suh)
      v = exl3::FloatToHalf(((rng() & 1) ? 1.0F : -1.0F) * sd(rng));
    for (auto& v : m.svh)
      v = exl3::FloatToHalf(((rng() & 1) ? 1.0F : -1.0F) * sd(rng));
    return m;
  }

  exl3::HostLinear Host() const {
    return {trellis.data(), suh.data(), svh.data(), in, out, k2};
  }
};

void TestUniformBitrate(std::mt19937& rng, int k2,
                        const rocm::Exl3Scratch& scratch) {
  constexpr std::uint32_t kIn = 512;
  constexpr std::uint32_t kOut = 384;
  constexpr std::uint32_t kRows = 64;
  const auto mat = SynthMatrix::Make(rng, kIn, kOut, k2, false);

  DevBuf<std::uint16_t> raw_tr(mat.trellis.size());
  raw_tr.Upload(mat.trellis);
  DevBuf<std::uint32_t> tiles(mat.trellis.size() / 2);
  rocm::Exl3RepackOne(raw_tr.ptr, tiles.ptr, kIn, kOut, k2, mat.front, nullptr);
  DevBuf<std::uint16_t> d_suh(kIn), d_svh(kOut);
  d_suh.Upload(mat.suh);
  d_svh.Upload(mat.svh);

  rocm::Exl3Weights w{};
  w.tiles = tiles.ptr;
  w.suh = reinterpret_cast<const __half*>(d_suh.ptr);
  w.svh = reinterpret_cast<const __half*>(d_svh.ptr);
  w.in = kIn;
  w.out = kOut;
  w.experts = 1;
  w.k2 = k2;
  w.front = mat.front;

  std::uniform_real_distribution<float> xd(-1.0F, 1.0F);
  std::vector<float> h_x(static_cast<std::size_t>(kRows) * kIn);
  for (auto& v : h_x)
    v = xd(rng);
  DevBuf<float> d_x(h_x.size());
  d_x.Upload(h_x);

  std::vector<float> ref(static_cast<std::size_t>(kRows) * kOut);
  const auto hl = mat.Host();
  for (std::uint32_t r = 0; r < kRows; ++r) {
    const auto yr = exl3::MatVec(
        hl, std::span<const float>(h_x.data() + static_cast<std::size_t>(r) * kIn,
                                   kIn));
    std::copy(yr.begin(), yr.end(),
              ref.begin() + static_cast<std::ptrdiff_t>(r * kOut));
  }

  // Test GEMV M=1, 2, 4, 8, 64 and verify M=1 == M=8 exact bit-identity on row 0.
  std::vector<float> row0_m1;
  for (std::uint32_t m : {1U, 2U, 4U, 8U, 64U}) {
    DevBuf<float> d_y(static_cast<std::size_t>(m) * kOut);
    if (!rocm::Exl3Linear(w, d_x.ptr, kIn, 1, nullptr, d_y.ptr, kOut, m,
                          scratch, nullptr)) {
      std::fprintf(stderr, "Exl3Linear failed for k2=%d m=%u\n", k2, m);
      std::exit(1);
    }
    CheckHip(hipDeviceSynchronize(), "Exl3Linear sync");
    const auto got = d_y.Download();
    float me = 0.0F;
    const double cos = Cosine(got.data(), ref.data(),
                              static_cast<std::size_t>(m) * kOut, &me);
    if (!(cos > 0.99995)) {
      std::fprintf(stderr,
                   "Exl3Linear cosine failed k2=%d m=%u: cos=%.8f max_err=%g\n",
                   k2, m, cos, me);
      std::exit(1);
    }
    if (m == 1) {
      row0_m1.assign(got.begin(), got.begin() + kOut);
    } else if (m == 8) {
      for (std::uint32_t o = 0; o < kOut; ++o) {
        if (got[o] != row0_m1[o]) {
          std::fprintf(stderr,
                       "Batch invariance M=1 vs M=8 broken at k2=%d col=%u: "
                       "%g vs %g\n",
                       k2, o, row0_m1[o], got[o]);
          std::exit(1);
        }
      }
    }
  }

  // Test WMMA Exl3LinearGemm (M=64)
  {
    DevBuf<float> d_y(static_cast<std::size_t>(kRows) * kOut);
    rocm::Exl3GemmRoute route{};
    if (!rocm::Exl3LinearGemm(w, d_x.ptr, kIn, 1, nullptr, kRows, d_y.ptr, kOut,
                              kRows, route, scratch, nullptr)) {
      std::fprintf(stderr, "Exl3LinearGemm failed for k2=%d\n", k2);
      std::exit(1);
    }
    CheckHip(hipDeviceSynchronize(), "Exl3LinearGemm sync");
    const auto got = d_y.Download();
    float me = 0.0F;
    const double cos = Cosine(got.data(), ref.data(), got.size(), &me);
    if (!(cos > 0.9999)) {
      std::fprintf(stderr,
                   "Exl3LinearGemm cosine failed k2=%d: cos=%.8f max_err=%g\n",
                   k2, cos, me);
      std::exit(1);
    }
  }

  // Test Exl3DequantizeBf16 against ReconstructFullOutIn
  {
    DevBuf<std::uint16_t> d_bf16(static_cast<std::size_t>(kOut) * kIn);
    if (!rocm::Exl3DequantizeBf16(w, 0, d_bf16.ptr, kIn, nullptr)) {
      std::fprintf(stderr, "Exl3DequantizeBf16 failed for k2=%d\n", k2);
      std::exit(1);
    }
    CheckHip(hipDeviceSynchronize(), "Exl3DequantizeBf16 sync");
    const auto got_bf16 = d_bf16.Download();
    std::vector<float> got_f(got_bf16.size());
    for (std::size_t i = 0; i < got_bf16.size(); ++i)
      got_f[i] = Bf16ToF32Host(got_bf16[i]);
    const auto full = exl3::ReconstructFullOutIn(hl);
    float me = 0.0F;
    const double cos = Cosine(got_f.data(), full.data(), full.size(), &me);
    if (!(cos > 0.9998)) {
      std::fprintf(stderr,
                   "Exl3DequantizeBf16 cosine failed k2=%d: cos=%.8f max_err=%g\n",
                   k2, cos, me);
      std::exit(1);
    }
  }

  // Test Exl3DequantizeQ8 against ReconstructFullOutIn
  {
    const std::size_t q8_bytes = rocm::Exl3Q8Bytes(w);
    DevBuf<std::uint8_t> d_q8(q8_bytes);
    if (!rocm::Exl3DequantizeQ8(w, 0, d_q8.ptr, nullptr)) {
      std::fprintf(stderr, "Exl3DequantizeQ8 failed for k2=%d\n", k2);
      std::exit(1);
    }
    CheckHip(hipDeviceSynchronize(), "Exl3DequantizeQ8 sync");
    const auto q8 = d_q8.Download();
    std::vector<float> got_f(static_cast<std::size_t>(kOut) * kIn);
    const std::size_t blocks_per_row = kIn / 32;
    for (std::uint32_t o = 0; o < kOut; ++o) {
      for (std::size_t b = 0; b < blocks_per_row; ++b) {
        const std::uint8_t* blk = q8.data() + (o * blocks_per_row + b) * 34;
        std::uint16_t dh = 0;
        std::memcpy(&dh, blk, 2);
        const float d = exl3::HalfToFloat(dh);
        const auto* qs = reinterpret_cast<const std::int8_t*>(blk + 2);
        for (int j = 0; j < 32; ++j)
          got_f[static_cast<std::size_t>(o) * kIn + b * 32 + j] =
              d * static_cast<float>(qs[j]);
      }
    }
    const auto full = exl3::ReconstructFullOutIn(hl);
    float me = 0.0F;
    const double cos = Cosine(got_f.data(), full.data(), full.size(), &me);
    if (!(cos > 0.9995)) {
      std::fprintf(stderr,
                   "Exl3DequantizeQ8 cosine failed k2=%d: cos=%.8f max_err=%g\n",
                   k2, cos, me);
      std::exit(1);
    }
  }
}

void TestMixedWidthMoE(std::mt19937& rng, const rocm::Exl3Scratch& scratch) {
  // 8 routed experts with mixed half-bit and integer rates matching 2.18/3.16 bpw:
  // {2.0, 2.5, 3.0, 3.5, 4.0, 2.5, 2.0, 3.5} bpw -> k2 = {4, 5, 6, 7, 8, 5, 4, 7}
  constexpr std::uint32_t kE = 8;
  constexpr std::uint32_t kLatent = 256;
  constexpr std::uint32_t kInter = 512;
  const int ek2[kE] = {4, 5, 6, 7, 8, 5, 4, 7};

  std::vector<SynthMatrix> w1_h, w2_h;
  std::vector<std::uint64_t> w1_off(kE), w2_off(kE);
  std::vector<std::uint8_t> k2_u8(kE);
  std::vector<std::uint16_t> w1_suh_all, w1_svh_all, w2_suh_all, w2_svh_all;
  std::uint64_t cur1 = 0, cur2 = 0;

  for (std::uint32_t e = 0; e < kE; ++e) {
    k2_u8[e] = static_cast<std::uint8_t>(ek2[e]);
    w1_h.push_back(SynthMatrix::Make(rng, kLatent, kInter, ek2[e], true));
    w2_h.push_back(SynthMatrix::Make(rng, kInter, kLatent, ek2[e], true));
    w1_off[e] = cur1;
    w2_off[e] = cur2;
    cur1 += w1_h.back().trellis.size() / 2;
    cur2 += w2_h.back().trellis.size() / 2;
    w1_suh_all.insert(w1_suh_all.end(), w1_h.back().suh.begin(),
                      w1_h.back().suh.end());
    w1_svh_all.insert(w1_svh_all.end(), w1_h.back().svh.begin(),
                      w1_h.back().svh.end());
    w2_suh_all.insert(w2_suh_all.end(), w2_h.back().suh.begin(),
                      w2_h.back().suh.end());
    w2_svh_all.insert(w2_svh_all.end(), w2_h.back().svh.begin(),
                      w2_h.back().svh.end());
  }

  DevBuf<std::uint32_t> d_w1_tiles(cur1), d_w2_tiles(cur2);
  for (std::uint32_t e = 0; e < kE; ++e) {
    DevBuf<std::uint16_t> r1(w1_h[e].trellis.size()), r2(w2_h[e].trellis.size());
    r1.Upload(w1_h[e].trellis);
    r2.Upload(w2_h[e].trellis);
    rocm::Exl3RepackOne(r1.ptr, d_w1_tiles.ptr + w1_off[e], kLatent, kInter,
                        ek2[e], w1_h[e].front, nullptr);
    rocm::Exl3RepackOne(r2.ptr, d_w2_tiles.ptr + w2_off[e], kInter, kLatent,
                        ek2[e], w2_h[e].front, nullptr);
  }
  DevBuf<std::uint16_t> d_w1_suh(w1_suh_all.size()), d_w1_svh(w1_svh_all.size());
  DevBuf<std::uint16_t> d_w2_suh(w2_suh_all.size()), d_w2_svh(w2_svh_all.size());
  d_w1_suh.Upload(w1_suh_all);
  d_w1_svh.Upload(w1_svh_all);
  d_w2_suh.Upload(w2_suh_all);
  d_w2_svh.Upload(w2_svh_all);
  DevBuf<std::uint64_t> d_w1_off(kE), d_w2_off(kE);
  DevBuf<std::uint8_t> d_k2(kE);
  d_w1_off.Upload(w1_off);
  d_w2_off.Upload(w2_off);
  d_k2.Upload(k2_u8);

  rocm::Exl3Weights w1{}, w2{};
  w1.tiles = d_w1_tiles.ptr;
  w1.suh = reinterpret_cast<const __half*>(d_w1_suh.ptr);
  w1.svh = reinterpret_cast<const __half*>(d_w1_svh.ptr);
  w1.in = kLatent;
  w1.out = kInter;
  w1.experts = kE;
  w1.k2 = 0;
  w1.front = w1_h[0].front;
  w1.expert_word_offsets = d_w1_off.ptr;
  w1.expert_k2 = d_k2.ptr;

  w2.tiles = d_w2_tiles.ptr;
  w2.suh = reinterpret_cast<const __half*>(d_w2_suh.ptr);
  w2.svh = reinterpret_cast<const __half*>(d_w2_svh.ptr);
  w2.in = kInter;
  w2.out = kLatent;
  w2.experts = kE;
  w2.k2 = 0;
  w2.front = w2_h[0].front;
  w2.expert_word_offsets = d_w2_off.ptr;
  w2.expert_k2 = d_k2.ptr;

  // 1. Decode mixed-expert 2-matrix clamped_relu2 test (3 tokens x top-4 experts = 12 rows)
  constexpr std::uint32_t kTokens = 3;
  constexpr std::uint32_t kTopK = 4;
  constexpr std::uint32_t kAssigns = kTokens * kTopK;
  std::uniform_real_distribution<float> xd(-1.0F, 1.0F);
  std::vector<float> h_x(static_cast<std::size_t>(kTokens) * kLatent);
  std::vector<std::uint16_t> h_x_bf16(h_x.size());
  for (std::size_t i = 0; i < h_x.size(); ++i) {
    h_x_bf16[i] = F32ToBf16Host(xd(rng));
    h_x[i] = Bf16ToF32Host(h_x_bf16[i]);
  }
  const std::vector<std::int32_t> h_ids = {1, 3, 4, 0, 7, 2, 5, 6, 4, 1, 7, 3};

  std::vector<float> ref_out(static_cast<std::size_t>(kAssigns) * kLatent);
  for (std::uint32_t a = 0; a < kAssigns; ++a) {
    const std::uint32_t tok = a / kTopK;
    const auto e = static_cast<std::uint32_t>(h_ids[a]);
    auto mid = exl3::MatVec(
        w1_h[e].Host(),
        std::span<const float>(h_x.data() + static_cast<std::size_t>(tok) * kLatent,
                               kLatent));
    for (float& v : mid)
      v = exl3::ClampedRelu2(v);
    const auto out = exl3::MatVec(w2_h[e].Host(), mid);
    std::copy(out.begin(), out.end(),
              ref_out.begin() + static_cast<std::ptrdiff_t>(a * kLatent));
  }

  DevBuf<std::uint16_t> d_x_bf16(h_x_bf16.size());
  d_x_bf16.Upload(h_x_bf16);
  DevBuf<std::int32_t> d_ids(h_ids.size());
  d_ids.Upload(h_ids);
  DevBuf<float> d_mid(static_cast<std::size_t>(kAssigns) * kInter);
  DevBuf<float> d_out(static_cast<std::size_t>(kAssigns) * kLatent);

  rocm::Exl3LinearIO io1{};
  io1.x_bf16 = d_x_bf16.ptr;
  io1.clamped_relu2_output = true;
  if (!rocm::Exl3Linear(w1, nullptr, kLatent, kTopK, d_ids.ptr, d_mid.ptr,
                        kInter, kAssigns, scratch, nullptr, io1)) {
    std::fprintf(stderr, "Mixed-expert w1 Exl3Linear failed\n");
    std::exit(1);
  }
  if (!rocm::Exl3Linear(w2, d_mid.ptr, kInter, 1, d_ids.ptr, d_out.ptr, kLatent,
                        kAssigns, scratch, nullptr)) {
    std::fprintf(stderr, "Mixed-expert w2 Exl3Linear failed\n");
    std::exit(1);
  }
  CheckHip(hipDeviceSynchronize(), "Mixed-expert decode sync");
  const auto got_decode = d_out.Download();
  float me = 0.0F;
  const double cos_dec =
      Cosine(got_decode.data(), ref_out.data(), ref_out.size(), &me);
  if (!(cos_dec > 0.9999)) {
    std::fprintf(stderr,
                 "Mixed-expert decode cosine failed: cos=%.8f max_err=%g\n",
                 cos_dec, me);
    std::exit(1);
  }

  // 2. Routed WMMA mixed-expert prefill test (32 tokens routed across all 8 mixed experts)
  constexpr std::uint32_t kPrefillToks = 32;
  std::vector<__half> h_xh(static_cast<std::size_t>(kPrefillToks) * kLatent);
  std::vector<float> h_xf(h_xh.size());
  for (std::size_t i = 0; i < h_xf.size(); ++i) {
    const std::uint16_t h16 = exl3::FloatToHalf(xd(rng));
    h_xh[i] = std::bit_cast<__half>(h16);
    h_xf[i] = exl3::HalfToFloat(h16);
  }
  std::vector<std::int32_t> bounds(kE + 1, 0);
  std::vector<std::int32_t> x_rows, y_rows, route_tiles;
  std::int32_t cur = 0;
  for (std::uint32_t e = 0; e < kE; ++e) {
    bounds[e] = cur;
    const int count = 5 + static_cast<int>(e % 4);  // 5..8 rows per expert
    for (int j = 0; j < count; ++j) {
      x_rows.push_back(static_cast<std::int32_t>((e * 7 + j * 3) % kPrefillToks));
      y_rows.push_back(cur);
      ++cur;
    }
    const int n_rt = (count + 127) / 128;
    for (int rt = 0; rt < n_rt; ++rt)
      route_tiles.push_back(static_cast<std::int32_t>((rt << 16) | e));
  }
  bounds[kE] = cur;

  std::vector<float> ref_gemm(static_cast<std::size_t>(cur) * kLatent);
  for (std::uint32_t e = 0; e < kE; ++e) {
    for (int p = bounds[e]; p < bounds[e + 1]; ++p) {
      const int xr = x_rows[p];
      auto mid = exl3::MatVec(
          w1_h[e].Host(),
          std::span<const float>(h_xf.data() + static_cast<std::size_t>(xr) * kLatent,
                                 kLatent));
      for (float& v : mid)
        v = exl3::ClampedRelu2(v);
      const auto out = exl3::MatVec(w2_h[e].Host(), mid);
      std::copy(out.begin(), out.end(),
                ref_gemm.begin() + static_cast<std::ptrdiff_t>(p * kLatent));
    }
  }

  DevBuf<__half> d_xh(h_xh.size());
  d_xh.Upload(h_xh);
  DevBuf<std::int32_t> d_bounds(bounds.size()), d_xrows(x_rows.size()),
      d_yrows(y_rows.size()), d_rtiles(route_tiles.size());
  d_bounds.Upload(bounds);
  d_xrows.Upload(x_rows);
  d_yrows.Upload(y_rows);
  d_rtiles.Upload(route_tiles);

  rocm::Exl3GemmRoute r1_route{d_rtiles.ptr,
                               static_cast<std::uint32_t>(route_tiles.size()),
                               d_bounds.ptr, d_xrows.ptr, d_yrows.ptr};
  rocm::Exl3GemmRoute r2_route{d_rtiles.ptr,
                               static_cast<std::uint32_t>(route_tiles.size()),
                               d_bounds.ptr, nullptr, nullptr};
  DevBuf<__half> d_mid_h(static_cast<std::size_t>(cur) * kInter);
  DevBuf<float> d_gemm_out(static_cast<std::size_t>(cur) * kLatent);

  rocm::Exl3GemmOut out1{};
  out1.x_half = d_xh.ptr;
  out1.y_half = d_mid_h.ptr;
  out1.fused_input = true;
  out1.clamped_relu2_output = true;
  if (!rocm::Exl3LinearGemm(w1, nullptr, kLatent, 1, nullptr,
                            static_cast<std::uint32_t>(cur), nullptr, kInter,
                            static_cast<std::uint32_t>(cur), r1_route, scratch,
                            nullptr, out1)) {
    std::fprintf(stderr, "Mixed-expert w1 Exl3LinearGemm failed\n");
    std::exit(1);
  }

  rocm::Exl3GemmOut out2{};
  out2.x_half = d_mid_h.ptr;
  out2.fused_input = true;
  if (!rocm::Exl3LinearGemm(w2, nullptr, kInter, 1, nullptr,
                            static_cast<std::uint32_t>(cur), d_gemm_out.ptr,
                            kLatent, static_cast<std::uint32_t>(cur), r2_route,
                            scratch, nullptr, out2)) {
    std::fprintf(stderr, "Mixed-expert w2 Exl3LinearGemm failed\n");
    std::exit(1);
  }
  CheckHip(hipDeviceSynchronize(), "Mixed-expert WMMA sync");
  const auto got_gemm = d_gemm_out.Download();
  const double cos_gemm =
      Cosine(got_gemm.data(), ref_gemm.data(), ref_gemm.size(), &me);
  if (!(cos_gemm > 0.9998)) {
    std::fprintf(stderr,
                 "Mixed-expert WMMA cosine failed: cos=%.8f max_err=%g\n",
                 cos_gemm, me);
    std::exit(1);
  }
}

}  // namespace

int main() {
  int devs = 0;
  if (hipGetDeviceCount(&devs) != hipSuccess || devs == 0) {
    std::fprintf(stderr, "No HIP device available\n");
    return 1;
  }

  DevBuf<__half> s_xh(1024 * 4096);
  DevBuf<float> s_part(16 * 128 * 4096);
  DevBuf<unsigned> s_done(128 * 64);
  CheckHip(hipMemset(s_done.ptr, 0, s_done.count * sizeof(unsigned)),
           "memset done");
  const rocm::Exl3Scratch scratch{s_xh.ptr,   s_xh.count,   s_part.ptr,
                                  s_part.count, s_done.ptr, s_done.count};

  std::mt19937 rng(0x588ABC01U);
  for (int k2 : {3, 4, 5, 6, 7, 8, 10, 12, 16}) {
    TestUniformBitrate(rng, k2, scratch);
  }
  TestMixedWidthMoE(rng, scratch);

  std::printf(
      "exl3_ops_test PASS (uniform 1.5..8.0 bpw + mixed-expert clamped_relu2 "
      "GEMV/WMMA + BF16/Q8 dequant verified)\n");
  return 0;
}
