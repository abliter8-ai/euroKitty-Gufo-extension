// EXL3 mul1 trellis linears for gfx1151 wave32 across integer and half-bit
// widths k2 in {2,3,4,5,6,7,8,10,12,14,16} (1.0..8.0 bpw), with native
// workgroup-uniform per-expert mixed-bitrate dispatch.
//
// Adapted from qwen38-flash-next-exl3-gufo-extension (MIT, Copyright 2026 gufo
// contributors) and Crucible (Apache-2.0, Copyright 2026 jaedync).
// See THIRD_PARTY_NOTICES.md.
#include "exl3/rocm/exl3.hpp"

#include <hip/hip_fp16.h>

#include <algorithm>

#include "exl3/format.hpp"

namespace gufo::ext::nemochonk_exl3::rocm {
namespace {

namespace fmt = ::gufo::ext::nemochonk_exl3;

constexpr int kWaves = 8;
constexpr int kBlockThreads = kWaves * 32;
constexpr int kStageWords = 8192;
constexpr int kNarrowRing = 4;

__device__ __forceinline__ float RoundH(float v) {
  return __half2float(__float2half(v));
}

__device__ __forceinline__ std::uint16_t F32ToBf16(float x) {
  const unsigned u = __float_as_uint(x);
  if ((u & 0x7FFFFFFFU) > 0x7F800000U)
    return static_cast<std::uint16_t>((u >> 16) | 0x40U);
  return static_cast<std::uint16_t>((u + 0x7FFFU + ((u >> 16) & 1U)) >> 16);
}

__device__ __forceinline__ uint2 PackBf16x4(float a, float b, float c,
                                            float d) {
  const unsigned lo =
      static_cast<unsigned>(F32ToBf16(a)) |
      (static_cast<unsigned>(F32ToBf16(b)) << 16);
  const unsigned hi =
      static_cast<unsigned>(F32ToBf16(c)) |
      (static_cast<unsigned>(F32ToBf16(d)) << 16);
  return uint2{lo, hi};
}

__device__ __forceinline__ float4 LoadBf16x4(const std::uint16_t* p) {
  const uint2 v = *reinterpret_cast<const uint2*>(p);
  return float4{__uint_as_float(v.x << 16), __uint_as_float(v.x & 0xFFFF0000U),
                __uint_as_float(v.y << 16), __uint_as_float(v.y & 0xFFFF0000U)};
}

/// Mistral 5 clamped ReLU^2: (16 * tanh(max(a, 0) / 16))^2.
__device__ __forceinline__ float ClampedRelu2Dev(float a) {
  const float r = fmaxf(a, 0.0F);
  const float q = __expf(-r * 0.125F);
  const float h = 16.0F * (1.0F - q) / (1.0F + q);
  return h * h;
}

template<int M>
__device__ __forceinline__ float XorLane(float v) {
  const int x = __float_as_int(v);
  if constexpr (M == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        x, x, 0x76543210U, 0xFEDCBA98U, false, false));
  } else {
    return __int_as_float(
        __builtin_amdgcn_update_dpp(0, x, 0x160 + M, 0xF, 0xF, false));
  }
}

template<int M>
__device__ __forceinline__ void WhtStage(float v[4], int lane) {
  const float sign = (lane & M) ? -1.0F : 1.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __builtin_fmaf(v[i], sign, XorLane<M>(v[i]));
}

__device__ __forceinline__ void Wht128(float v[4]) {
  const int lane = threadIdx.x & 31;
  const float a0 = v[0] + v[1];
  const float a1 = v[0] - v[1];
  const float a2 = v[2] + v[3];
  const float a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
  WhtStage<1>(v, lane);
  WhtStage<2>(v, lane);
  WhtStage<4>(v, lane);
  WhtStage<8>(v, lane);
  WhtStage<16>(v, lane);
}

template<int M>
__device__ __forceinline__ float XorLaneFold(float v) {
  const int x = __float_as_int(v);
  if constexpr (M == 16) {
    return __int_as_float(__builtin_amdgcn_permlanex16(
        x, x, 0x76543210U, 0xFEDCBA98U, false, false));
  } else {
    return __int_as_float(
        __builtin_amdgcn_update_dpp(0, x, 0x160 + M, 0xF, 0xF, true));
  }
}

template<int M>
__device__ __forceinline__ void WhtStageSigned(float* v, int lane) {
  const float sign = (lane & M) ? -1.0F : 1.0F;
#pragma unroll
  for (int i = 0; i < 4; ++i)
    v[i] = __builtin_fmaf(XorLaneFold<M>(v[i]), sign, v[i]);
}

__device__ __forceinline__ void Wht128Signed(float v[4]) {
  const int lane = threadIdx.x & 31;
  const float a0 = v[0] + v[1];
  const float a1 = v[0] - v[1];
  const float a2 = v[2] + v[3];
  const float a3 = v[2] - v[3];
  v[0] = a0 + a2;
  v[1] = a1 + a3;
  v[2] = a0 - a2;
  v[3] = a1 - a3;
  WhtStageSigned<1>(v, lane);
  WhtStageSigned<2>(v, lane);
  WhtStageSigned<4>(v, lane);
  WhtStageSigned<8>(v, lane);
  WhtStageSigned<16>(v, lane);
}

__device__ __forceinline__ std::uint32_t HalfPairScaled(float a, float b,
                                                        float scale) {
  std::uint32_t h;
  asm("v_fma_mixlo_f16 %0, %1, %2, 0" : "=v"(h) : "v"(a), "v"(scale));
  asm("v_fma_mixhi_f16 %0, %1, %2, 0" : "+v"(h) : "v"(b), "v"(scale));
  return h;
}

__device__ __forceinline__ float SignOfLane() {
  return (__builtin_popcount(threadIdx.x & 31) & 1) != 0 ? -1.0F : 1.0F;
}

__device__ __forceinline__ std::uint32_t Mul1Product(std::uint32_t x) {
  std::uint32_t hi;
  std::uint32_t p;
  asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel_hi:[0,1]"
      : "=v"(hi)
      : "v"(x), "s"(0x83DC0000U));
  asm("v_mad_u32_u16 %0, %1.l, 0xd12d, %2" : "=v"(p) : "v"(x), "v"(hi));
  return p;
}

__device__ __forceinline__ std::uint32_t Mul1ProductHi(std::uint32_t x) {
  std::uint32_t hi;
  std::uint32_t p;
  asm("v_pk_mul_lo_u16 %0, %1, %2 op_sel:[1,0] op_sel_hi:[1,1]"
      : "=v"(hi)
      : "v"(x), "s"(0x83DC0000U));
  asm("v_mad_u32_u16 %0, %1.h, 0xd12d, %2" : "=v"(p) : "v"(x), "v"(hi));
  return p;
}

__device__ __forceinline__ __half2 Mul1Pair(std::uint32_t p0,
                                            std::uint32_t p1) {
  const std::uint32_t s0 = __builtin_amdgcn_sad_u8(p0, 0U, 0x64006400U);
  std::uint32_t packed = __builtin_amdgcn_sad_hi_u8(p1, 0U, s0);
  const __half2 h = *reinterpret_cast<__half2*>(&packed);
  const __half2 inv =
      __halves2half2(__ushort_as_half(0x1EEE), __ushort_as_half(0x1EEE));
  const __half2 bias =
      __halves2half2(__ushort_as_half(0xC931), __ushort_as_half(0xC931));
  return __hfma2(h, inv, bias);
}

template<int K2>
__device__ __forceinline__ void DecodeLane(std::uint32_t w0, std::uint32_t w1,
                                           std::uint32_t w2, std::uint32_t w3,
                                           int shift, __half2 P[4]) {
  std::uint32_t st[8];
  fmt::LaneStates<K2>(w0, w1, w2, w3, shift, st);
  std::uint32_t p[8];
#pragma unroll
  for (int j = 0; j < 8; ++j)
    p[j] = Mul1Product(st[j]);
  P[0] = Mul1Pair(p[0], p[1]);
  P[1] = Mul1Pair(p[2], p[3]);
  P[2] = Mul1Pair(p[4], p[5]);
  P[3] = Mul1Pair(p[6], p[7]);
}

__device__ __forceinline__ float Dot2(__half2 a, __half2 b, float c) {
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  return __builtin_amdgcn_fdot2(*reinterpret_cast<h2*>(&a),
                                *reinterpret_cast<h2*>(&b), c, false);
}

constexpr int kBufferWord3 = 0x31004000;

__device__ __forceinline__ __amdgpu_buffer_rsrc_t
StreamRsrc(const std::uint32_t* base, std::uint32_t bytes) {
  return __builtin_amdgcn_make_buffer_rsrc(
      const_cast<std::uint32_t*>(base), static_cast<short>(0),
      static_cast<int>(bytes), kBufferWord3);
}

struct LinearArgs {
  Exl3Weights w;
  const float* x{nullptr};
  const __half* x16{nullptr};
  const std::uint16_t* x_bf16{nullptr};
  std::uint32_t ldx{0};
  std::uint32_t x_div{1};
  const std::int32_t* ids{nullptr};
  float* y{nullptr};
  std::uint16_t* y_bf16{nullptr};
  std::uint32_t ldy{0};
  std::uint32_t rows{0};
  __half* xh{nullptr};
  float* partial{nullptr};
  int splits{1};
  unsigned* done{nullptr};
  bool clamped_relu2_input{false};
  bool clamped_relu2_output{false};
};

__device__ __forceinline__ std::uint32_t ExpertOf(const LinearArgs& a,
                                                  std::uint32_t row) {
  return a.ids != nullptr ? static_cast<std::uint32_t>(a.ids[row]) : 0U;
}

/// Dispatch helper covering all 11 legal ExLlamaV3 mul1 bitrates.
template<class Fn>
__host__ __device__ __forceinline__ bool DispatchK2(int k2, Fn&& fn) {
  switch (k2) {
    case 2:
      fn.template operator()<2>();
      return true;
    case 3:
      fn.template operator()<3>();
      return true;
    case 4:
      fn.template operator()<4>();
      return true;
    case 5:
      fn.template operator()<5>();
      return true;
    case 6:
      fn.template operator()<6>();
      return true;
    case 7:
      fn.template operator()<7>();
      return true;
    case 8:
      fn.template operator()<8>();
      return true;
    case 10:
      fn.template operator()<10>();
      return true;
    case 12:
      fn.template operator()<12>();
      return true;
    case 14:
      fn.template operator()<14>();
      return true;
    case 16:
      fn.template operator()<16>();
      return true;
    default:
      return false;
  }
}

__global__ void __launch_bounds__(kBlockThreads) Exl3InputKernel(LinearArgs a) {
  const std::uint32_t blocks = a.w.in / 128;
  const std::uint32_t item = blockIdx.x * kWaves + (threadIdx.x >> 5);
  if (item >= a.rows * blocks)
    return;
  const std::uint32_t row = item / blocks;
  const std::uint32_t blk = item % blocks;
  const std::uint32_t lane = threadIdx.x & 31;
  const std::uint32_t c0 = blk * 128 + lane * 4;
  const std::size_t at = static_cast<std::size_t>(row / a.x_div) * a.ldx + c0;
  const __half* suh =
      a.w.suh + static_cast<std::size_t>(ExpertOf(a, row)) * a.w.in + c0;
  float x[4];
  if (a.x16 != nullptr) {
    const uint2 h = *reinterpret_cast<const uint2*>(a.x16 + at);
    const float2 lo = __half22float2(*reinterpret_cast<const __half2*>(&h.x));
    const float2 hi = __half22float2(*reinterpret_cast<const __half2*>(&h.y));
    x[0] = lo.x;
    x[1] = lo.y;
    x[2] = hi.x;
    x[3] = hi.y;
  } else if (a.x_bf16 != nullptr) {
    const float4 f = LoadBf16x4(a.x_bf16 + at);
    x[0] = RoundH(a.clamped_relu2_input ? ClampedRelu2Dev(f.x) : f.x);
    x[1] = RoundH(a.clamped_relu2_input ? ClampedRelu2Dev(f.y) : f.y);
    x[2] = RoundH(a.clamped_relu2_input ? ClampedRelu2Dev(f.z) : f.z);
    x[3] = RoundH(a.clamped_relu2_input ? ClampedRelu2Dev(f.w) : f.w);
  } else {
    const float4 f = *reinterpret_cast<const float4*>(a.x + at);
    x[0] = RoundH(a.clamped_relu2_input ? ClampedRelu2Dev(f.x) : f.x);
    x[1] = RoundH(a.clamped_relu2_input ? ClampedRelu2Dev(f.y) : f.y);
    x[2] = RoundH(a.clamped_relu2_input ? ClampedRelu2Dev(f.z) : f.z);
    x[3] = RoundH(a.clamped_relu2_input ? ClampedRelu2Dev(f.w) : f.w);
  }
  const uint2 sh = *reinterpret_cast<const uint2*>(suh);
  const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sh.x));
  const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sh.y));
  float v[4] = {RoundH(x[0] * s01.x), RoundH(x[1] * s01.y),
                RoundH(x[2] * s23.x), RoundH(x[3] * s23.y)};
  Wht128(v);
  __half* dst = a.xh + static_cast<std::size_t>(row) * a.w.in + c0;
  const __half2 out[2] = {
      __floats2half2_rn(v[0] * fmt::kHadamardNorm, v[1] * fmt::kHadamardNorm),
      __floats2half2_rn(v[2] * fmt::kHadamardNorm, v[3] * fmt::kHadamardNorm)};
  *reinterpret_cast<uint2*>(dst) = *reinterpret_cast<const uint2*>(out);
}

template<int K2, int R, int Ring>
__device__ __forceinline__ void GemvBody(
    const LinearArgs& a, const unsigned group_index, const unsigned split,
    const unsigned zb, const unsigned groups, std::uint32_t* xs,
    unsigned& last_split) {
  constexpr int T = fmt::TileDwords(K2);
  constexpr int kWords = fmt::LaneLoadDwords(K2);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int A = static_cast<int>(a.w.in >> 4);
  const int span = A / a.splits;
  const int s = static_cast<int>(split);
  const int a0 = s * span;
  const std::uint32_t row0 = zb * R;
  const int nrows = static_cast<int>(min(a.rows - row0, std::uint32_t{R}));
  const int b = static_cast<int>(group_index) * kWaves + wave;
  const fmt::LaneWindow<K2> win(lane);
  const int q = lane & 3;
  const std::uint32_t expert = ExpertOf(a, row0);

  const int items = a.splits * static_cast<int>(groups);
  const bool front = a.w.front != 0;
  const std::size_t first =
      front ? (static_cast<std::size_t>(s) * groups + group_index) * 32 +
                  static_cast<std::size_t>(wave) * 4
            : static_cast<std::size_t>(b) * A + a0;
  const __amdgpu_buffer_rsrc_t rs = StreamRsrc(
      a.w.tiles + a.w.ExpertWordOffset(expert) + first * T,
      front
          ? static_cast<std::uint32_t>(
                (static_cast<std::size_t>(A) * (a.w.out / 16) - first) * T * 4)
          : static_cast<std::uint32_t>(span * T * 4));
  const int v0 = 4 * win.d0;
  const int v1 = 4 * ((win.d0 + 1) % T);
  const int v2 = 4 * ((win.d0 + 2) % T);
  [[maybe_unused]] const int v3 = 4 * ((win.d0 + 3) % T);

  constexpr int kRing = Ring;
  static_assert(8 % kRing == 0);
  std::uint32_t ring[kRing][kWords];
  const auto load = [&](int t, std::uint32_t (&w)[kWords]) {
    const int so = (front ? ((t >> 2) * items * 32 + (t & 3)) : t) * T * 4;
    w[0] = __builtin_amdgcn_raw_buffer_load_b32(rs, v0, so, 0);
    w[1] = __builtin_amdgcn_raw_buffer_load_b32(rs, v1, so, 0);
    w[2] = __builtin_amdgcn_raw_buffer_load_b32(rs, v2, so, 0);
    if constexpr (kWords == 4)
      w[3] = __builtin_amdgcn_raw_buffer_load_b32(rs, v3, so, 0);
  };
#pragma unroll
  for (int f = 0; f < kRing; ++f)
    load(f, ring[f]);

  constexpr int kChunk = 1024 / R >= 8 ? 1024 / R / 8 * 8 : 8;
  float acc[R][2];
#pragma unroll
  for (int r = 0; r < R; ++r)
    acc[r][0] = acc[r][1] = 0.0F;

  for (int c0 = 0; c0 < span; c0 += kChunk) {
    const int chunk = min(kChunk, span - c0);
    if (c0 > 0)
      __syncthreads();
    {
      auto* xsh = reinterpret_cast<__half*>(xs);
      const int blocks = chunk / 8;
      const float norm_sign = fmt::kHadamardNorm * SignOfLane();
      for (int task = wave; task < R * blocks; task += kWaves) {
        const int r = task / blocks;
        const int blk = task - r * blocks;
        const int c = (a0 + c0) * 16 + blk * 128 + lane * 4;
        float v[4] = {0.0F, 0.0F, 0.0F, 0.0F};
        if (r < nrows) {
          const std::uint32_t row = row0 + r;
          const std::size_t at =
              static_cast<std::size_t>(row / a.x_div) * a.ldx + c;
          const float4 f = a.x_bf16 != nullptr
                               ? LoadBf16x4(a.x_bf16 + at)
                               : *reinterpret_cast<const float4*>(a.x + at);
          float in[4] = {f.x, f.y, f.z, f.w};
          if (a.clamped_relu2_input) {
#pragma unroll
            for (int i = 0; i < 4; ++i)
              in[i] = ClampedRelu2Dev(in[i]);
          }
          const __half* suh =
              a.w.suh + static_cast<std::size_t>(ExpertOf(a, row)) * a.w.in + c;
          const uint2 sh = *reinterpret_cast<const uint2*>(suh);
          const __half2 s01 = *reinterpret_cast<const __half2*>(&sh.x);
          const __half2 s23 = *reinterpret_cast<const __half2*>(&sh.y);
          const float2 lo =
              __half22float2(__hmul2(__floats2half2_rn(in[0], in[1]), s01));
          const float2 hi =
              __half22float2(__hmul2(__floats2half2_rn(in[2], in[3]), s23));
          v[0] = lo.x;
          v[1] = lo.y;
          v[2] = hi.x;
          v[3] = hi.y;
        }
        Wht128Signed(v);
        __half* dst = xsh + r * chunk * 16 + blk * 128 + lane * 4;
        *reinterpret_cast<uint2*>(dst) =
            uint2{HalfPairScaled(v[0], v[1], norm_sign),
                  HalfPairScaled(v[2], v[3], norm_sign)};
      }
    }
    __syncthreads();
    for (int t0 = c0; t0 < c0 + chunk; t0 += kRing) {
#pragma unroll
      for (int f = 0; f < kRing; ++f) {
        const int t = t0 + f;
        const std::uint32_t w0 = ring[f][0];
        const std::uint32_t w1 = ring[f][1];
        const std::uint32_t w2 = ring[f][2];
        std::uint32_t w3 = 0U;
        if constexpr (kWords == 4)
          w3 = ring[f][3];
        load(t + kRing, ring[f]);
        __half2 P[4];
        DecodeLane<K2>(w0, w1, w2, w3, win.shift, P);
#pragma unroll
        for (int r = 0; r < R; ++r) {
          const std::uint32_t* xr = xs + (r * chunk + (t - c0)) * 8;
          std::uint32_t xa = xr[q];
          std::uint32_t xb = xr[4 + q];
          const __half2 ha = *reinterpret_cast<__half2*>(&xa);
          const __half2 hb = *reinterpret_cast<__half2*>(&xb);
          acc[r][0] = Dot2(P[0], ha, acc[r][0]);
          acc[r][0] = Dot2(P[1], hb, acc[r][0]);
          acc[r][1] = Dot2(P[2], ha, acc[r][1]);
          acc[r][1] = Dot2(P[3], hb, acc[r][1]);
        }
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; ++r) {
#pragma unroll
    for (int c = 0; c < 2; ++c) {
      float v = acc[r][c];
      v += __shfl_xor(v, 1, 32);
      v += __shfl_xor(v, 2, 32);
      acc[r][c] = v;
    }
  }
  const int col = 16 * wave + lane / 4;
  const int group = static_cast<int>(group_index);
  float* sums = reinterpret_cast<float*>(xs);
  if (a.splits == 1) {
    __syncthreads();
    if (q == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        sums[r * 128 + col] = acc[r][0];
        sums[r * 128 + col + 8] = acc[r][1];
      }
    }
    __syncthreads();
  } else {
    if (q == 0) {
#pragma unroll
      for (int r = 0; r < R; ++r) {
        if (r < nrows) {
          float* out =
              a.partial +
              (static_cast<std::size_t>(s) * a.rows + row0 + r) * a.w.out +
              group * 128;
          out[col] = acc[r][0];
          out[col + 8] = acc[r][1];
        }
      }
    }
    __threadfence();
    __syncthreads();
    unsigned* counter = a.done + zb * groups + group_index;
    if (threadIdx.x == 0)
      last_split =
          atomicAdd(counter, 1U) == static_cast<unsigned>(a.splits - 1);
    __syncthreads();
    if (!last_split)
      return;
    __threadfence();
    if (threadIdx.x == 0)
      *counter = 0U;
  }

  const __half* svh_base = a.w.svh + group * 128 + lane * 4;
  const float out_norm_sign = fmt::kHadamardNorm * SignOfLane();
  for (int r = wave; r < nrows; r += kWaves) {
    const std::uint32_t row = row0 + r;
    float v[4];
    if (a.splits == 1) {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = 0.0F + sums[r * 128 + lane * 4 + i];
    } else {
#pragma unroll
      for (int i = 0; i < 4; ++i)
        v[i] = 0.0F;
      for (int sp = 0; sp < a.splits; ++sp) {
        const float* p =
            a.partial +
            (static_cast<std::size_t>(sp) * a.rows + row) * a.w.out +
            group * 128 + lane * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i)
          v[i] += __builtin_nontemporal_load(p + i);
      }
    }
    Wht128Signed(v);
    const __half* svh =
        svh_base + static_cast<std::size_t>(ExpertOf(a, row)) * a.w.out;
    const uint2 sh = *reinterpret_cast<const uint2*>(svh);
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&sh.x));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&sh.y));
    float o0 = v[0] * (out_norm_sign * s01.x);
    float o1 = v[1] * (out_norm_sign * s01.y);
    float o2 = v[2] * (out_norm_sign * s23.x);
    float o3 = v[3] * (out_norm_sign * s23.y);
    if (a.clamped_relu2_output) {
      o0 = ClampedRelu2Dev(o0);
      o1 = ClampedRelu2Dev(o1);
      o2 = ClampedRelu2Dev(o2);
      o3 = ClampedRelu2Dev(o3);
    }
    const std::size_t dst_off =
        static_cast<std::size_t>(row) * a.ldy + group * 128 + lane * 4;
    if (a.y_bf16 != nullptr) {
      *reinterpret_cast<uint2*>(a.y_bf16 + dst_off) =
          PackBf16x4(o0, o1, o2, o3);
    } else {
      *reinterpret_cast<float4*>(a.y + dst_off) = float4{o0, o1, o2, o3};
    }
  }
}

template<int K2, int R, int Ring>
__global__ void __launch_bounds__(kBlockThreads) Exl3GemvKernel(LinearArgs a) {
  __shared__ std::uint32_t xs[kStageWords];
  __shared__ unsigned last_split;
  GemvBody<K2, R, Ring>(a, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.x, xs,
                        last_split);
}

/// Workgroup-uniform mixed-expert GEMV: one (token, expert) row per blockIdx.z,
/// so every wave in the CTA executes the same expert and the same k2.
__global__ void __launch_bounds__(kBlockThreads)
    Exl3GemvMixedExpertKernel(LinearArgs a) {
  __shared__ std::uint32_t xs[kStageWords];
  __shared__ unsigned last_split;
  const std::uint32_t expert = ExpertOf(a, blockIdx.z);
  const int ek2 = __builtin_amdgcn_readfirstlane(a.w.ExpertK2(expert));
  DispatchK2(ek2, [&]<int K2>() {
    GemvBody<K2, 1, 8>(a, blockIdx.x, blockIdx.y, blockIdx.z, gridDim.x, xs,
                       last_split);
  });
}

struct GroupArgs {
  LinearArgs job[kExl3GroupJobs];
  unsigned start[kExl3GroupJobs + 1];
  unsigned groups[kExl3GroupJobs];
  int k2[kExl3GroupJobs];
  int count;
};

template<int R>
__global__ void __launch_bounds__(kBlockThreads)
    Exl3GemvGroupKernel(GroupArgs g) {
  __shared__ std::uint32_t xs[kStageWords];
  __shared__ unsigned last_split;
  int j = 0;
  while (j + 1 < g.count && blockIdx.x >= g.start[j + 1])
    ++j;
  const LinearArgs& a = g.job[j];
  const unsigned groups = g.groups[j];
  unsigned local = blockIdx.x - g.start[j];
  const unsigned group = local % groups;
  local /= groups;
  const unsigned split = local % static_cast<unsigned>(a.splits);
  const unsigned zb = local / static_cast<unsigned>(a.splits);
  const int jk2 = a.ids != nullptr && a.w.IsMixed()
                      ? __builtin_amdgcn_readfirstlane(
                            a.w.ExpertK2(ExpertOf(a, zb)))
                      : g.k2[j];
  DispatchK2(jk2, [&]<int K2>() {
    if (a.ids != nullptr)
      GemvBody<K2, 1, 8>(a, group, split, zb, groups, xs, last_split);
    else
      GemvBody<K2, R, R == 1 ? 4 : kNarrowRing>(a, group, split, zb, groups, xs,
                                                last_split);
  });
}

template<int K2>
void LaunchGemv(const LinearArgs& a, int rows_per_block, hipStream_t stream) {
  const std::uint32_t groups = (a.w.out / 16 + kWaves - 1) / kWaves;
  const std::uint32_t row_blocks =
      (a.rows + rows_per_block - 1) / rows_per_block;
  const dim3 grid(groups, static_cast<unsigned>(a.splits), row_blocks);
  if (rows_per_block == 1) {
    if (a.ids != nullptr)
      hipLaunchKernelGGL((Exl3GemvKernel<K2, 1, 8>), grid, dim3(kBlockThreads),
                         0, stream, a);
    else
      hipLaunchKernelGGL((Exl3GemvKernel<K2, 1, 4>), grid, dim3(kBlockThreads),
                         0, stream, a);
  } else if (rows_per_block == kExl3GemvWideRows) {
    hipLaunchKernelGGL((Exl3GemvKernel<K2, kExl3GemvWideRows, 8>), grid,
                       dim3(kBlockThreads), 0, stream, a);
  } else if (rows_per_block == 2) {
    hipLaunchKernelGGL((Exl3GemvKernel<K2, 2, kNarrowRing>), grid,
                       dim3(kBlockThreads), 0, stream, a);
  } else if (rows_per_block == 4) {
    hipLaunchKernelGGL((Exl3GemvKernel<K2, 4, kNarrowRing>), grid,
                       dim3(kBlockThreads), 0, stream, a);
  } else {
    hipLaunchKernelGGL((Exl3GemvKernel<K2, kExl3GemvRows, kNarrowRing>), grid,
                       dim3(kBlockThreads), 0, stream, a);
  }
}

int Splits(const Exl3Weights& w, bool experts) {
  const int A = static_cast<int>(w.in / 16);
  const int groups = static_cast<int>((w.out / 16 + kWaves - 1) / kWaves);
  const int target_blocks = experts ? 20 : 80;
  int min_splits = 1;
  while (A / min_splits > 128)
    min_splits *= 2;
  int best = min_splits;
  for (int s = min_splits; s <= A / 8; ++s) {
    if (A % s == 0 && (A / s) % 8 == 0) {
      best = s;
      if (groups * s >= target_blocks)
        break;
    }
  }
  return best;
}

// ---------------- WMMA Prompt Prefill GEMM ----------------
using v16h = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using v8f = __attribute__((__vector_size__(8 * sizeof(float)))) float;

constexpr int kGemmWaves = 8;
constexpr int kFusedWaves = 20;
constexpr int kGemmTiles = 8;
constexpr int kTransformedTiles = 8;
constexpr int kDownBlocks = 2;

struct GemmArgs {
  Exl3Weights w;
  const __half* xh;
  std::uint32_t ldx;
  Exl3GemmOut out;
  float* y;
  std::uint32_t ldy;
  std::uint32_t rows;
  Exl3GemmRoute route;
};

/// Pair p0(q) (always even) and p0(q) + 1 (always odd): state(p0+1) ends
/// ceil(K2 / 2) = (K2 + 1) >> 1 bits after state(p0), so both states always fit
/// inside a single 24-bit window (<= 32 bits, 2 dwords) for all K2 <= 16.
template<int K2>
struct AFragWindow {
  static_assert(fmt::IsValidK2(K2));
  int dword[4];
  int shift[4];
  GUFO_EXL3_HD explicit AFragWindow(int lane) {
    const int m = lane & 15;
    const int jsel = (m >= 8 ? 4 : 0) + (lane >= 16 ? 2 : 0);
    constexpr int kDwords = fmt::TileDwords(K2);
    constexpr int kBits = 32 * kDwords;
    for (int q = 0; q < 4; ++q) {
      const int p0 = 8 * (4 * (m & 7) + q) + jsel;
      const int s = ((fmt::StepEndBits(K2, p0) - 16) % kBits + kBits) % kBits;
      const int dw = (s - 1 >= 0) ? (s - 1) / 32 : -1;
      dword[q] = (dw + kDwords) % kDwords;
      shift[q] = s - dw * 32;
    }
  }
};

template<int K2>
__device__ __forceinline__ void DecodeAHalf(const std::uint32_t (&w)[8],
                                            const AFragWindow<K2>& win,
                                            std::uint32_t own[4]) {
  constexpr int kPairStep = (K2 + 1) >> 1;
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    const std::uint32_t a =
        fmt::AlignBit(w[2 * q], w[2 * q + 1], 32 - win.shift[q]);
    const __half2 h =
        Mul1Pair(Mul1ProductHi(a), Mul1Product(a >> (16 - kPairStep)));
    own[q] = __builtin_bit_cast(std::uint32_t, h);
  }
}

__device__ __forceinline__ void LdsBarrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

template<int K2, bool Fused, int W, int CB, int RT>
__device__ __forceinline__ void GemmBody(const GemmArgs& g, __half* stage,
                                         int* rows_y) {
  constexpr int kBlocks = CB;
  constexpr int kStep = Fused ? 128 : 64;
  constexpr int kStepPitch = kStep + 8;
  constexpr int kParts = kStep / 8;
  constexpr int kCols = W * kBlocks * 16;
  static_assert(kCols % 128 == 0);
  constexpr int kOutPitch = kCols + 4;
  constexpr int T = fmt::TileDwords(K2);

  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int A = static_cast<int>(g.w.in >> 4);
  const int B = static_cast<int>(g.w.out >> 4);

  int cb[kBlocks];
  bool has[kBlocks];
#pragma unroll
  for (int u = 0; u < kBlocks; ++u) {
    cb[u] = static_cast<int>(blockIdx.x) * kBlocks * W + u * W + wave;
    has[u] = cb[u] < B;
  }

  std::uint32_t expert = 0;
  int begin = 0;
  int end = 0;
  if (g.route.tiles != nullptr) {
    const std::int32_t item = g.route.tiles[blockIdx.y];
    expert = static_cast<std::uint32_t>(item & 0xFFFF);
    begin = g.route.bounds[expert] + (item >> 16) * RT * 16;
    end = min(g.route.bounds[expert + 1], begin + RT * 16);
  } else {
    begin = static_cast<int>(blockIdx.y) * RT * 16;
    end = min(static_cast<int>(g.rows), begin + RT * 16);
  }
  if (begin >= end)
    return;

  const int live = __builtin_amdgcn_readfirstlane((end - begin + 15) / 16);
  const auto x_row = [&](int p) -> int {
    return g.route.x_rows != nullptr ? g.route.x_rows[p] : p;
  };

  const int front = g.w.front;
  const int front_span = front != 0 ? A / front : 1;
  const int front_items = front * (B / 8);
  const std::uint32_t* exp_tiles = g.w.tiles + g.w.ExpertWordOffset(expert);
  __amdgpu_buffer_rsrc_t rs[kBlocks];
#pragma unroll
  for (int u = 0; u < kBlocks; ++u) {
    const std::size_t first =
        front != 0 ? Exl3FrontTile(has[u] ? cb[u] : 0, 0, A, B, front)
                   : static_cast<std::size_t>(has[u] ? cb[u] : 0) * A;
    const std::size_t words =
        front != 0 ? (static_cast<std::size_t>(A) * B - first) * T
                   : static_cast<std::size_t>(A) * T;
    rs[u] = StreamRsrc(exp_tiles + first * T,
                       has[u] ? static_cast<std::uint32_t>(words * 4) : 0U);
  }

  const int m = lane & 15;
  const bool reader = ((m & 1) == 0) == (lane < 16);
  const AFragWindow<K2> win(reader ? m : m + 16);
  int voff[8];
#pragma unroll
  for (int q = 0; q < 4; ++q) {
    voff[2 * q] = 4 * win.dword[q];
    voff[2 * q + 1] = 4 * ((win.dword[q] + 1) % T);
  }

  v8f acc[kBlocks][RT];
#pragma unroll
  for (int u = 0; u < kBlocks; ++u)
#pragma unroll
    for (int j = 0; j < RT; ++j)
      acc[u][j] = v8f{0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};

  constexpr int kAhead = 1;
  constexpr int kTilesPerChunk = kStep / 16;
  constexpr int kStageLoads = RT * 16 * kParts / (W * 32);
  std::uint32_t ring[kBlocks][kAhead][8];
  const auto load_tile = [&](int u, int a, std::uint32_t (&w)[8]) {
    int tile = a;
    if (front != 0) {
      const int sp = a / front_span;
      const int a2 = a - sp * front_span;
      tile = ((a2 >> 2) * front_items + sp * (B / 8)) * 32 + (a2 & 3);
    }
    const int so = tile * T * 4;
#pragma unroll
    for (int i = 0; i < 8; ++i)
      w[i] = __builtin_amdgcn_raw_buffer_load_b32(rs[u], voff[i], so, 0);
  };
#pragma unroll
  for (int u = 0; u < kBlocks; ++u)
#pragma unroll
    for (int f = 0; f < kAhead; ++f)
      load_tile(u, f, ring[u][f]);

  int stage_row[kStageLoads];
#pragma unroll
  for (int n = 0; n < kStageLoads; ++n) {
    const int r = (n * W * 32 + static_cast<int>(threadIdx.x)) / kParts;
    const int p = begin + r;
    stage_row[n] = r < live * 16 && p < end ? x_row(p) : -1;
  }

  for (int t = static_cast<int>(threadIdx.x); t < RT * 16; t += W * 32) {
    const int p = begin + t;
    rows_y[t] =
        p < end ? (g.route.y_rows != nullptr ? g.route.y_rows[p] : p) : -1;
  }

  uint4 staged[kStageLoads];
  const auto load_stage = [&](int k) {
#pragma unroll
    for (int n = 0; n < kStageLoads; ++n) {
      const int i = n * W * 32 + static_cast<int>(threadIdx.x);
      const int row = stage_row[n];
      staged[n] = row >= 0 ? *reinterpret_cast<const uint4*>(
                                 g.xh + static_cast<std::size_t>(row) * g.ldx +
                                 k + (i % kParts) * 8)
                           : uint4{0U, 0U, 0U, 0U};
    }
  };

  constexpr int kFusedRows = Fused ? (RT * 16 + W - 1) / W : 1;
  int fused_row[kFusedRows];
  uint2 raw[kFusedRows];
  uint2 raw_suh{0U, 0U};
  const __half* suh = g.w.suh + static_cast<std::size_t>(expert) * g.w.in;
  if constexpr (Fused) {
#pragma unroll
    for (int n = 0; n < kFusedRows; ++n) {
      const int r = n * W + wave;
      const int p = begin + r;
      fused_row[n] = r < live * 16 && p < end ? x_row(p) : -1;
    }
  }
  const auto load_fused = [&](int k) {
#pragma unroll
    for (int n = 0; n < kFusedRows; ++n) {
      const int row = fused_row[n];
      raw[n] =
          row >= 0
              ? *reinterpret_cast<const uint2*>(
                    g.xh + static_cast<std::size_t>(row) * g.ldx + k + lane * 4)
              : uint2{0U, 0U};
    }
    raw_suh = *reinterpret_cast<const uint2*>(suh + k + lane * 4);
  };

  const float norm_sign = fmt::kHadamardNorm * SignOfLane();
  if constexpr (Fused)
    load_fused(0);
  else
    load_stage(0);

  for (int k0 = 0; k0 < static_cast<int>(g.w.in); k0 += kStep) {
    __syncthreads();
    if constexpr (Fused) {
      const __half2 s01 = *reinterpret_cast<const __half2*>(&raw_suh.x);
      const __half2 s23 = *reinterpret_cast<const __half2*>(&raw_suh.y);
#pragma unroll
      for (int n = 0; n < kFusedRows; ++n) {
        if (n * W + wave >= live * 16)
          break;
        if (fused_row[n] < 0) {
          *reinterpret_cast<uint2*>(stage + (n * W + wave) * kStepPitch +
                                    lane * 4) = uint2{0U, 0U};
          continue;
        }
        const float2 lo = __half22float2(
            __hmul2(*reinterpret_cast<const __half2*>(&raw[n].x), s01));
        const float2 hi2 = __half22float2(
            __hmul2(*reinterpret_cast<const __half2*>(&raw[n].y), s23));
        float v[4] = {lo.x, lo.y, hi2.x, hi2.y};
        Wht128Signed(v);
        *reinterpret_cast<uint2*>(stage + (n * W + wave) * kStepPitch +
                                  lane * 4) =
            uint2{HalfPairScaled(v[0], v[1], norm_sign),
                  HalfPairScaled(v[2], v[3], norm_sign)};
      }
    } else {
#pragma unroll
      for (int n = 0; n < kStageLoads; ++n) {
        const int i = n * W * 32 + static_cast<int>(threadIdx.x);
        *reinterpret_cast<uint4*>(stage + (i / kParts) * kStepPitch +
                                  (i % kParts) * 8) = staged[n];
      }
    }
    __syncthreads();
    if (k0 + kStep < static_cast<int>(g.w.in)) {
      if constexpr (Fused)
        load_fused(k0 + kStep);
      else
        load_stage(k0 + kStep);
    }
#pragma unroll
    for (int kk = 0; kk < kTilesPerChunk; ++kk) {
      const int a = k0 / 16 + kk;
      v16h af[kBlocks];
#pragma unroll
      for (int u = 0; u < kBlocks; ++u) {
        std::uint32_t own[4];
        DecodeAHalf<K2>(ring[u][kk % kAhead], win, own);
        load_tile(u, a + kAhead, ring[u][kk % kAhead]);
        std::uint32_t frag[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          frag[i] = own[i];
          frag[4 + i] = __builtin_amdgcn_permlanex16(0U, own[i], 0x76543210U,
                                                     0xFEDCBA98U, false, false);
        }
        __builtin_memcpy(&af[u], frag, 32);
      }
#pragma unroll
      for (int j = 0; j < RT; ++j) {
        if (j < live) {
          v16h bf;
          __builtin_memcpy(
              &bf, stage + (j * 16 + (lane & 15)) * kStepPitch + kk * 16, 32);
#pragma unroll
          for (int u = 0; u < kBlocks; ++u)
            acc[u][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af[u], bf,
                                                                   acc[u][j]);
        }
      }
    }
  }

  float* out = reinterpret_cast<float*>(stage);
  const __half* svh = g.w.svh + static_cast<std::size_t>(expert) * g.w.out;
  const __half* next_suh =
      g.out.next_suh != nullptr
          ? g.out.next_suh + static_cast<std::size_t>(expert) * g.w.out
          : nullptr;
  constexpr int kGroups = kCols / 128;
  constexpr int kTasks = (16 * kGroups + W - 1) / W;
  const int col0 = static_cast<int>(blockIdx.x) * kCols;

  float sv[kTasks][4];
  uint2 ns[kTasks];
#pragma unroll
  for (int n = 0; n < kTasks; ++n) {
    const int task = wave + n * W;
    const int grp = task % kGroups;
    const int c = col0 + grp * 128 + lane * 4;
    ns[n] = uint2{0U, 0U};
    if (task >= 16 * kGroups || col0 + grp * 128 >= static_cast<int>(g.w.out))
      continue;
    const uint2 v = *reinterpret_cast<const uint2*>(svh + c);
    const float2 s01 = __half22float2(*reinterpret_cast<const __half2*>(&v.x));
    const float2 s23 = __half22float2(*reinterpret_cast<const __half2*>(&v.y));
    const float out_sign = SignOfLane();
    sv[n][0] = s01.x * fmt::kHadamardNorm * out_sign;
    sv[n][1] = s01.y * fmt::kHadamardNorm * out_sign;
    sv[n][2] = s23.x * fmt::kHadamardNorm * out_sign;
    sv[n][3] = s23.y * fmt::kHadamardNorm * out_sign;
    if (next_suh != nullptr)
      ns[n] = *reinterpret_cast<const uint2*>(next_suh + c);
  }

  for (int j = 0; j < RT; ++j) {
    if (j >= live)
      break;
    LdsBarrier();
#pragma unroll
    for (int t = 0; t < RT; ++t) {
      if (t != j)
        continue;
#pragma unroll
      for (int u = 0; u < kBlocks; ++u) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const int col = (u * W + wave) * 16 + 2 * i + (lane >> 4);
          out[(lane & 15) * kOutPitch + col] = acc[u][t][i];
        }
      }
    }
    LdsBarrier();
    int row[kTasks];
    float4 o[kTasks];
#pragma unroll
    for (int n = 0; n < kTasks; ++n) {
      const int task = wave + n * W;
      const int r = task / kGroups;
      const int grp = task % kGroups;
      row[n] = -1;
      if (task >= 16 * kGroups || col0 + grp * 128 >= static_cast<int>(g.w.out))
        continue;
      row[n] = rows_y[j * 16 + r];
      if (row[n] < 0)
        continue;
      o[n] = *reinterpret_cast<const float4*>(out + r * kOutPitch + grp * 128 +
                                              lane * 4);
    }
#pragma unroll
    for (int n = 0; n < kTasks; ++n) {
      if (row[n] < 0)
        continue;
      const int grp = (wave + n * W) % kGroups;
      const int c = col0 + grp * 128 + lane * 4;
      float v[4] = {o[n].x, o[n].y, o[n].z, o[n].w};
      Wht128Signed(v);
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        v[i] *= sv[n][i];
        if (g.out.clamped_relu2_output)
          v[i] = ClampedRelu2Dev(v[i]);
      }
      const std::size_t at = static_cast<std::size_t>(row[n]) * g.ldy + c;
      if (next_suh != nullptr) {
        const __half2 n01 = *reinterpret_cast<const __half2*>(&ns[n].x);
        const __half2 n23 = *reinterpret_cast<const __half2*>(&ns[n].y);
        const float2 a01 =
            __half22float2(__hmul2(__floats2half2_rn(v[0], v[1]), n01));
        const float2 a23 =
            __half22float2(__hmul2(__floats2half2_rn(v[2], v[3]), n23));
        v[0] = a01.x;
        v[1] = a01.y;
        v[2] = a23.x;
        v[3] = a23.y;
        Wht128Signed(v);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          v[i] *= norm_sign;
          asm volatile("" : "+v"(v[i]));
        }
        *reinterpret_cast<uint2*>(g.out.y_half + at) = uint2{
            HalfPairScaled(v[0], v[1], 1.0F), HalfPairScaled(v[2], v[3], 1.0F)};
        continue;
      }
      if (g.out.y_half != nullptr) {
        const __half2 h[2] = {__floats2half2_rn(v[0], v[1]),
                              __floats2half2_rn(v[2], v[3])};
        *reinterpret_cast<uint2*>(g.out.y_half + at) =
            *reinterpret_cast<const uint2*>(h);
      } else if (g.out.y_bf16 != nullptr) {
        *reinterpret_cast<uint2*>(g.out.y_bf16 + at) =
            PackBf16x4(v[0], v[1], v[2], v[3]);
      } else {
        *reinterpret_cast<float4*>(g.y + at) = float4{v[0], v[1], v[2], v[3]};
      }
    }
  }
}

template<int K2, bool Fused, int W, int CB, int RT>
__global__ void __launch_bounds__(W * 32) Exl3GemmKernel(GemmArgs g) {
  constexpr int kStep = Fused ? 128 : 64;
  constexpr int kStepPitch = kStep + 8;
  constexpr int kOutPitch = W * CB * 16 + 4;
  __shared__ __half
      stage[(RT * 16 * kStepPitch > 16 * kOutPitch * 2) ? RT * 16 * kStepPitch
                                                        : 16 * kOutPitch * 2];
  __shared__ int rows_y[RT * 16];
  GemmBody<K2, Fused, W, CB, RT>(g, stage, rows_y);
}

template<bool Fused, int W, int CB, int RT>
__global__ void __launch_bounds__(W * 32) Exl3GemmMixedKernel(GemmArgs g) {
  constexpr int kStep = Fused ? 128 : 64;
  constexpr int kStepPitch = kStep + 8;
  constexpr int kOutPitch = W * CB * 16 + 4;
  __shared__ __half
      stage[(RT * 16 * kStepPitch > 16 * kOutPitch * 2) ? RT * 16 * kStepPitch
                                                        : 16 * kOutPitch * 2];
  __shared__ int rows_y[RT * 16];
  const std::uint32_t expert =
      g.route.tiles != nullptr
          ? static_cast<std::uint32_t>(g.route.tiles[blockIdx.y] & 0xFFFF)
          : 0U;
  const int ek2 = __builtin_amdgcn_readfirstlane(g.w.ExpertK2(expert));
  DispatchK2(ek2, [&]<int K2>() {
    GemmBody<K2, Fused, W, CB, RT>(g, stage, rows_y);
  });
}

// ---------------- GPU Q8_0 and BF16 Dequantization ----------------
constexpr int kDequantWaves = 16;
constexpr int kDequantThreads = kDequantWaves * 32;

template<int K2, bool ToBf16>
__global__ void __launch_bounds__(kDequantThreads)
    Exl3DequantBlockKernel(Exl3Weights w, std::uint32_t expert,
                           std::uint8_t* dst, std::uint32_t bf16_stride) {
  __shared__ float m[128 * 128];
  const auto cell = [](int a, int b) { return a * 128 + ((a + b) & 127); };
  constexpr int T = fmt::TileDwords(K2);
  constexpr int kWords = fmt::LaneLoadDwords(K2);
  const int lane = threadIdx.x & 31;
  const int wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 5);
  const int A = static_cast<int>(w.in >> 4);
  const int g = static_cast<int>(blockIdx.x);
  const int ib = static_cast<int>(blockIdx.y);
  const std::uint32_t* tiles = w.tiles + w.ExpertWordOffset(expert);
  const fmt::LaneWindow<K2> win(lane);
  const int r0 = 2 * (lane & 3);
  const int c0 = lane >> 2;

  if (wave < 8) {
    std::uint32_t tw[8][kWords];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      const std::size_t cbk = static_cast<std::size_t>(g) * 8 + wave;
      const std::size_t ak = static_cast<std::size_t>(ib) * 8 + t;
      const std::uint32_t* tile =
          tiles + (w.front != 0 ? Exl3FrontTile(cbk, ak, A, w.out / 16, w.front)
                                : cbk * A + ak) *
                      T;
      tw[t][0] = tile[win.d0];
      tw[t][1] = tile[(win.d0 + 1) % T];
      tw[t][2] = tile[(win.d0 + 2) % T];
      if constexpr (kWords == 4)
        tw[t][3] = tile[(win.d0 + 3) % T];
    }
    float v[8][8];
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      std::uint32_t w3 = 0U;
      if constexpr (kWords == 4)
        w3 = tw[t][3];
      __half2 P[4];
      DecodeLane<K2>(tw[t][0], tw[t][1], tw[t][2], w3, win.shift, P);
      const float2 p0 = __half22float2(P[0]);
      const float2 p1 = __half22float2(P[1]);
      const float2 p2 = __half22float2(P[2]);
      const float2 p3 = __half22float2(P[3]);
      v[t][0] = p0.x;
      v[t][1] = p0.y;
      v[t][2] = p1.x;
      v[t][3] = p1.y;
      v[t][4] = p2.x;
      v[t][5] = p2.y;
      v[t][6] = p3.x;
      v[t][7] = p3.y;
    }
    const auto pair = [&](float& lo, float& hi) {
      const float x = lo;
      lo = x + hi;
      hi = x - hi;
    };
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int i = 0; i < 8; i += 2)
        pair(v[t][i], v[t][i + 1]);
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      WhtStageSigned<1>(&v[t][0], lane);
      WhtStageSigned<1>(&v[t][4], lane);
    }
#pragma unroll
    for (int t = 0; t < 8; ++t) {
      WhtStageSigned<2>(&v[t][0], lane);
      WhtStageSigned<2>(&v[t][4], lane);
    }
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int c = 0; c < 8; c += 4) {
        pair(v[t][c], v[t][c + 2]);
        pair(v[t][c + 1], v[t][c + 3]);
      }
#pragma unroll
    for (int m4 = 1; m4 < 8; m4 *= 2)
#pragma unroll
      for (int t = 0; t < 8; ++t)
        if ((t & m4) == 0)
#pragma unroll
          for (int i = 0; i < 8; ++i)
            pair(v[t][i], v[t + m4][i]);
    const float norm_sign =
        fmt::kHadamardNorm *
        ((__builtin_popcount(lane & 3) & 1) != 0 ? -1.0F : 1.0F);
#pragma unroll
    for (int t = 0; t < 8; ++t)
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        const int a = 16 * t + 8 * ((i >> 1) & 1) + r0 + (i & 1);
        const int b = 16 * wave + c0 + 8 * (i >> 2);
        m[cell(a, b)] = v[t][i] * norm_sign;
      }
  }
  __syncthreads();

  const float norm_sign = fmt::kHadamardNorm * SignOfLane();
  for (int a = wave; a < 128; a += kDequantWaves) {
    float v[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
      v[i] = m[cell(a, lane * 4 + i)];
    Wht128Signed(v);
#pragma unroll
    for (int i = 0; i < 4; ++i)
      m[cell(a, lane * 4 + i)] = v[i] * norm_sign;
  }
  __syncthreads();

  const __half* suh = w.suh + static_cast<std::size_t>(expert) * w.in;
  const __half* svh = w.svh + static_cast<std::size_t>(expert) * w.out;

  if constexpr (ToBf16) {
    auto* out16 = reinterpret_cast<std::uint16_t*>(dst);
    for (int idx = static_cast<int>(threadIdx.x); idx < 128 * 32;
         idx += kDequantThreads) {
      const int b = idx >> 5;
      const int a0 = (idx & 31) * 4;
      const int o = g * 128 + b;
      const float so = __half2float(svh[o]);
      const float v0 = m[cell(a0 + 0, b)] * so * __half2float(suh[ib * 128 + a0 + 0]);
      const float v1 = m[cell(a0 + 1, b)] * so * __half2float(suh[ib * 128 + a0 + 1]);
      const float v2 = m[cell(a0 + 2, b)] * so * __half2float(suh[ib * 128 + a0 + 2]);
      const float v3 = m[cell(a0 + 3, b)] * so * __half2float(suh[ib * 128 + a0 + 3]);
      *reinterpret_cast<uint2*>(
          out16 + static_cast<std::size_t>(o) * bf16_stride + ib * 128 + a0) =
          PackBf16x4(v0, v1, v2, v3);
    }
    return;
  }

  const std::size_t row_bytes = static_cast<std::size_t>(w.in / 32) * 34;
  constexpr int kTasks = 128 * 4 / kDequantThreads;
  std::uint16_t packed[kTasks][17];
#pragma unroll
  for (int n = 0; n < kTasks; ++n) {
    const int task = n * kDequantThreads + static_cast<int>(threadIdx.x);
    const int b = task >> 2;
    const int q = task & 3;
    const int o = g * 128 + b;
    const float so = __half2float(svh[o]);
    float x[32];
    float amax = 0.0F;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
      const int a = q * 32 + i;
      x[i] = m[cell(a, b)] * so * __half2float(suh[ib * 128 + a]);
      amax = fmaxf(amax, fabsf(x[i]));
    }
    const float d = amax / 127.0F;
    const float id = d != 0.0F ? 1.0F / d : 0.0F;
    packed[n][0] = __half_as_ushort(__float2half(d));
#pragma unroll
    for (int i = 0; i < 16; ++i) {
      const auto lo = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(__float2int_rn(x[2 * i] * id)));
      const auto hi = static_cast<std::uint8_t>(
          static_cast<std::int8_t>(__float2int_rn(x[2 * i + 1] * id)));
      packed[n][1 + i] = static_cast<std::uint16_t>(lo | (hi << 8));
    }
  }
  __syncthreads();
  auto* bytes = reinterpret_cast<std::uint16_t*>(m);
#pragma unroll
  for (int n = 0; n < kTasks; ++n) {
    const int task = n * kDequantThreads + static_cast<int>(threadIdx.x);
    const int b = task >> 2;
    const int q = task & 3;
#pragma unroll
    for (int i = 0; i < 17; ++i)
      bytes[b * 68 + q * 17 + i] = packed[n][i];
  }
  __syncthreads();
  const auto* words = reinterpret_cast<const std::uint32_t*>(m);
  for (int i = static_cast<int>(threadIdx.x); i < 128 * 34;
       i += kDequantThreads) {
    const int b = i / 34;
    const int wd = i % 34;
    auto* row = reinterpret_cast<std::uint32_t*>(
        dst + static_cast<std::size_t>(g * 128 + b) * row_bytes + ib * 136);
    row[wd] = words[b * 34 + wd];
  }
}

__global__ void Exl3RepackOneKernel(const std::uint16_t* src,
                                    std::uint32_t* dst, std::uint32_t in,
                                    std::uint32_t out, int k2, int front) {
  const std::size_t T = static_cast<std::size_t>(fmt::TileDwords(k2));
  const std::size_t A = in / 16;
  const std::size_t B = out / 16;
  const std::size_t total = A * B * T;
  for (std::size_t i =
           blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
       i < total; i += static_cast<std::size_t>(gridDim.x) * blockDim.x) {
    const std::size_t w = i % T;
    const std::size_t tile = i / T;  // b * A + a
    const std::size_t b = tile / A;
    const std::size_t a = tile % A;
    const std::uint16_t* s = src + 2 * ((a * B + b) * T + w);
    const std::size_t at =
        front != 0
            ? Exl3FrontTile(b, a, A, B, static_cast<std::size_t>(front)) * T + w
            : i;
    dst[at] = static_cast<std::uint32_t>(s[0]) |
              (static_cast<std::uint32_t>(s[1]) << 16);
  }
}

}  // namespace

bool Exl3Linear(const Exl3Weights& w, const float* x, std::uint32_t ldx,
                std::uint32_t x_div, const std::int32_t* ids, float* y,
                std::uint32_t ldy, std::uint32_t rows,
                const Exl3Scratch& scratch, hipStream_t stream,
                const Exl3LinearIO& io) {
  if (rows == 0)
    return true;
  if (w.tiles == nullptr || w.in % 128 != 0 || w.out % 128 != 0 || x_div == 0 ||
      (!w.IsMixed() && !fmt::IsValidK2(w.k2)) ||
      (w.IsMixed() && ids == nullptr)) {
    return false;
  }
  const bool experts = ids != nullptr;
  const int splits = w.front != 0 ? w.front : Splits(w, experts);
  const std::uint32_t groups = w.out / 128;
  if (splits > 1 && (scratch.done == nullptr || scratch.done_elems < groups))
    return false;
  std::size_t chunk = rows;
  if (splits > 1) {
    chunk = std::min(
        scratch.partial_elems / (static_cast<std::size_t>(splits) * w.out),
        scratch.done_elems / groups);
    if (chunk < rows)
      chunk = chunk / kExl3GemvRows * kExl3GemvRows / x_div * x_div;
  }
  if (chunk == 0)
    return false;
  for (std::uint32_t r0 = 0; r0 < rows;
       r0 += static_cast<std::uint32_t>(chunk)) {
    const auto n =
        static_cast<std::uint32_t>(std::min<std::size_t>(chunk, rows - r0));
    LinearArgs a{
        w,
        x != nullptr ? x + static_cast<std::size_t>(r0 / x_div) * ldx : nullptr,
        nullptr,
        io.x_bf16 != nullptr
            ? io.x_bf16 + static_cast<std::size_t>(r0 / x_div) * ldx
            : nullptr,
        ldx,
        x_div,
        ids != nullptr ? ids + r0 : nullptr,
        y != nullptr ? y + static_cast<std::size_t>(r0) * ldy : nullptr,
        io.y_bf16 != nullptr ? io.y_bf16 + static_cast<std::size_t>(r0) * ldy
                             : nullptr,
        ldy,
        n,
        scratch.xh,
        scratch.partial,
        splits,
        scratch.done,
        io.clamped_relu2_input,
        io.clamped_relu2_output};
    if (w.IsMixed()) {
      const dim3 grid(groups, static_cast<unsigned>(splits), n);
      hipLaunchKernelGGL(Exl3GemvMixedExpertKernel, grid, dim3(kBlockThreads),
                         0, stream, a);
    } else {
      const int rows_per_block = experts || n == 1 ? 1
                                 : n <= 2          ? 2
                                 : n <= 4          ? 4
                                 : n > static_cast<std::uint32_t>(kExl3GemvRows)
                                     ? static_cast<int>(kExl3GemvWideRows)
                                     : static_cast<int>(kExl3GemvRows);
      if (!DispatchK2(w.k2, [&]<int K2>() {
            LaunchGemv<K2>(a, rows_per_block, stream);
          })) {
        return false;
      }
    }
  }
  return hipGetLastError() == hipSuccess;
}

bool Exl3LinearGroup(const Exl3Job* jobs, int count, const Exl3Scratch& scratch,
                     hipStream_t stream) {
  if (count < 1 || count > kExl3GroupJobs)
    return false;
  GroupArgs g{};
  g.count = count;
  std::uint32_t dense_rows = 1;
  for (int j = 0; j < count; ++j)
    if (jobs[j].ids == nullptr)
      dense_rows = std::max(dense_rows, jobs[j].rows);
  const unsigned R = dense_rows <= 1   ? 1
                     : dense_rows <= 2 ? 2
                     : dense_rows <= 4 ? 4
                                       : 8;
  std::size_t partial = 0;
  std::size_t done = 0;
  unsigned blocks = 0;
  for (int j = 0; j < count; ++j) {
    const Exl3Job& job = jobs[j];
    const Exl3Weights& w = job.w;
    if (job.rows == 0 || w.tiles == nullptr || w.in % 128 != 0 ||
        w.out % 128 != 0 || job.x_div == 0 ||
        (!w.IsMixed() && !fmt::IsValidK2(w.k2)) ||
        (w.IsMixed() && job.ids == nullptr) ||
        (job.ids == nullptr &&
         job.rows > static_cast<std::uint32_t>(kExl3GemvRows))) {
      return false;
    }
    const int splits = w.front != 0 ? w.front : Splits(w, job.ids != nullptr);
    const std::uint32_t groups = w.out / 128;
    g.job[j] = LinearArgs{w,
                          job.x,
                          nullptr,
                          job.io.x_bf16,
                          job.ldx,
                          job.x_div,
                          job.ids,
                          job.y,
                          job.io.y_bf16,
                          job.ldy,
                          job.rows,
                          scratch.xh,
                          scratch.partial + partial,
                          splits,
                          scratch.done + done,
                          job.io.clamped_relu2_input,
                          job.io.clamped_relu2_output};
    if (splits > 1) {
      partial += static_cast<std::size_t>(splits) * job.rows * w.out;
      done += static_cast<std::size_t>(job.rows) * groups;
    }
    g.groups[j] = groups;
    g.k2[j] = w.k2;
    g.start[j] = blocks;
    const unsigned row_blocks =
        job.ids != nullptr ? job.rows : (job.rows + R - 1) / R;
    blocks += groups * static_cast<unsigned>(splits) * row_blocks;
  }
  g.start[count] = blocks;
  if (partial > scratch.partial_elems ||
      (done > 0 && (scratch.done == nullptr || done > scratch.done_elems)))
    return false;
  switch (R) {
    case 1:
      hipLaunchKernelGGL(Exl3GemvGroupKernel<1>, dim3(blocks),
                         dim3(kBlockThreads), 0, stream, g);
      break;
    case 2:
      hipLaunchKernelGGL(Exl3GemvGroupKernel<2>, dim3(blocks),
                         dim3(kBlockThreads), 0, stream, g);
      break;
    case 4:
      hipLaunchKernelGGL(Exl3GemvGroupKernel<4>, dim3(blocks),
                         dim3(kBlockThreads), 0, stream, g);
      break;
    default:
      hipLaunchKernelGGL(Exl3GemvGroupKernel<8>, dim3(blocks),
                         dim3(kBlockThreads), 0, stream, g);
      break;
  }
  return hipGetLastError() == hipSuccess;
}

bool Exl3LinearGemm(const Exl3Weights& w, const float* x, std::uint32_t ldx,
                    std::uint32_t x_div, const std::int32_t* ids,
                    std::uint32_t x_rows, float* y, std::uint32_t ldy,
                    std::uint32_t rows, const Exl3GemmRoute& route,
                    const Exl3Scratch& scratch, hipStream_t stream,
                    const Exl3GemmOut& out) {
  if (w.tiles == nullptr || w.in % 128 != 0 || w.out % 128 != 0 || x_div == 0 ||
      (!w.IsMixed() && !fmt::IsValidK2(w.k2)) ||
      (w.IsMixed() && route.tiles == nullptr) ||
      (route.tiles != nullptr && !out.fused_input && !out.x_transformed &&
       static_cast<std::size_t>(x_rows) * w.in > scratch.xh_elems)) {
    return false;
  }
  const std::uint32_t row_tiles =
      route.tiles != nullptr
          ? route.n_tiles
          : (rows + kExl3TransformedGemmRows - 1) / kExl3TransformedGemmRows;
  if (row_tiles == 0 || x_rows == 0)
    return true;
  if (route.tiles == nullptr &&
      static_cast<std::size_t>(x_rows) * w.in > scratch.xh_elems) {
    const auto chunk = static_cast<std::uint32_t>(scratch.xh_elems / w.in /
                                                  kExl3TransformedGemmRows *
                                                  kExl3TransformedGemmRows);
    if (chunk == 0 || x_div != 1 || ids != nullptr)
      return false;
    for (std::uint32_t r0 = 0; r0 < rows; r0 += chunk) {
      const std::uint32_t n = std::min(chunk, rows - r0);
      Exl3GemmOut sub_out = out;
      if (sub_out.x_half != nullptr)
        sub_out.x_half += static_cast<std::size_t>(r0) * ldx;
      if (sub_out.x_bf16 != nullptr)
        sub_out.x_bf16 += static_cast<std::size_t>(r0) * ldx;
      if (sub_out.y_half != nullptr)
        sub_out.y_half += static_cast<std::size_t>(r0) * ldy;
      if (sub_out.y_bf16 != nullptr)
        sub_out.y_bf16 += static_cast<std::size_t>(r0) * ldy;
      if (!Exl3LinearGemm(
              w, x != nullptr ? x + static_cast<std::size_t>(r0) * ldx : nullptr,
              ldx, 1, nullptr, n,
              y != nullptr ? y + static_cast<std::size_t>(r0) * ldy : nullptr,
              ldy, n, route, scratch, stream, sub_out)) {
        return false;
      }
    }
    return true;
  }
  if (out.next_suh != nullptr && (out.y_half == nullptr || ldy != w.out))
    return false;
  if (out.fused_input || out.x_transformed) {
    if (route.tiles == nullptr || out.x_half == nullptr)
      return false;
    const GemmArgs g{w, out.x_half, w.in, out, y, ldy, rows, route};
    const dim3 grid((w.out + kGemmWaves * kDownBlocks * 16 - 1) /
                        (kGemmWaves * kDownBlocks * 16),
                    row_tiles);
    const dim3 block(kGemmWaves * 32);
    const dim3 fgrid((w.out + kFusedWaves * 32 - 1) / (kFusedWaves * 32),
                     row_tiles);
    const dim3 fblock(kFusedWaves * 32);
    if (out.x_transformed) {
      if (w.IsMixed()) {
        hipLaunchKernelGGL((Exl3GemmMixedKernel<false, kGemmWaves, kDownBlocks,
                                                kTransformedTiles>),
                           grid, block, 0, stream, g);
      } else if (!DispatchK2(w.k2, [&]<int K2>() {
                   hipLaunchKernelGGL(
                       (Exl3GemmKernel<K2, false, kGemmWaves, kDownBlocks,
                                       kTransformedTiles>),
                       grid, block, 0, stream, g);
                 })) {
        return false;
      }
      return hipGetLastError() == hipSuccess;
    }
    if (w.IsMixed()) {
      hipLaunchKernelGGL(
          (Exl3GemmMixedKernel<true, kFusedWaves, 2, kGemmTiles>), fgrid,
          fblock, 0, stream, g);
    } else if (!DispatchK2(w.k2, [&]<int K2>() {
                 hipLaunchKernelGGL(
                     (Exl3GemmKernel<K2, true, kFusedWaves, 2, kGemmTiles>),
                     fgrid, fblock, 0, stream, g);
               })) {
      return false;
    }
    return hipGetLastError() == hipSuccess;
  }

  LinearArgs in{w,          x,      out.x_half, out.x_bf16, ldx,     x_div,
                ids,        nullptr, nullptr,   0,          x_rows,  scratch.xh,
                nullptr,    1,      nullptr,    false,      false};
  const std::uint32_t in_items = x_rows * (w.in / 128);
  hipLaunchKernelGGL(Exl3InputKernel, dim3((in_items + kWaves - 1) / kWaves),
                     dim3(kBlockThreads), 0, stream, in);
  const GemmArgs g{w, scratch.xh, w.in, out, y, ldy, rows, route};
  const dim3 block(kGemmWaves * 32);
  const dim3 grid((w.out + 127) / 128, row_tiles);
  if (w.IsMixed()) {
    hipLaunchKernelGGL(
        (Exl3GemmMixedKernel<false, kGemmWaves, 1, kTransformedTiles>), grid,
        block, 0, stream, g);
  } else if (!DispatchK2(w.k2, [&]<int K2>() {
               hipLaunchKernelGGL(
                   (Exl3GemmKernel<K2, false, kGemmWaves, 1, kTransformedTiles>),
                   grid, block, 0, stream, g);
             })) {
    return false;
  }
  return hipGetLastError() == hipSuccess;
}

bool Exl3DequantizeQ8(const Exl3Weights& w, std::uint32_t expert, void* dst,
                      hipStream_t stream) {
  if (w.tiles == nullptr || w.in % 128 != 0 || w.out % 128 != 0 ||
      expert >= w.experts)
    return false;
  const int ek2 = w.ExpertK2(expert);
  const dim3 grid(w.out / 128, w.in / 128);
  auto* out = static_cast<std::uint8_t*>(dst);
  if (!DispatchK2(ek2, [&]<int K2>() {
        hipLaunchKernelGGL((Exl3DequantBlockKernel<K2, false>), grid,
                           dim3(kDequantThreads), 0, stream, w, expert, out, 0U);
      })) {
    return false;
  }
  return hipGetLastError() == hipSuccess;
}

bool Exl3DequantizeBf16(const Exl3Weights& w, std::uint32_t expert,
                        std::uint16_t* dst_bf16, std::uint32_t dst_stride,
                        hipStream_t stream) {
  if (w.tiles == nullptr || w.in % 128 != 0 || w.out % 128 != 0 ||
      expert >= w.experts || dst_stride < w.in)
    return false;
  const int ek2 = w.ExpertK2(expert);
  const dim3 grid(w.out / 128, w.in / 128);
  auto* out = reinterpret_cast<std::uint8_t*>(dst_bf16);
  if (!DispatchK2(ek2, [&]<int K2>() {
        hipLaunchKernelGGL((Exl3DequantBlockKernel<K2, true>), grid,
                           dim3(kDequantThreads), 0, stream, w, expert, out,
                           dst_stride);
      })) {
    return false;
  }
  return hipGetLastError() == hipSuccess;
}

void Exl3RepackOne(const std::uint16_t* src_trellis_d, std::uint32_t* dst_tiles,
                   std::uint32_t in, std::uint32_t out, int k2, int front,
                   hipStream_t stream) {
  const std::size_t total_words =
      static_cast<std::size_t>(in / 16) * (out / 16) * fmt::TileDwords(k2);
  const unsigned blocks = static_cast<unsigned>(
      std::min<std::size_t>(2048, (total_words + 255) / 256));
  hipLaunchKernelGGL(Exl3RepackOneKernel, dim3(blocks), dim3(256), 0, stream,
                     src_trellis_d, dst_tiles, in, out, k2, front);
}

int Exl3DecodeSplits(std::uint32_t in, std::uint32_t out, bool experts) {
  Exl3Weights w;
  w.in = in;
  w.out = out;
  return Splits(w, experts);
}

}  // namespace gufo::ext::nemochonk_exl3::rocm
